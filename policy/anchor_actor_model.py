# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# xiaotaoliu@tencent.com, nrwu@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

from functools import partial
from typing_extensions import override
from packaging.version import Version
from typing import Any, Dict, List, Tuple

import torch
from megatron.core import package_info
from megatron.core import mpu, parallel_state
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.fusions.fused_cross_entropy import fused_vocab_parallel_cross_entropy
from megatron.training import print_rank_0

from gpatch.core.device_type import is_wxacc1
from gpatch.core.ppo_helper import calculate_kl_loss, _VocabParallelEntropy
from gpatch.core.tensor_parallel.mappings import all_gather_to_context_parallel_region
from gpatch.core.aligner_helper import (
    get_ltor_masks_and_position_ids,
    get_iterator_k_split_list,
    from_parallel_logits_to_logprobs,
    masked_mean,
    average_losses_across_data_parallel_group,
    get_last_rank,
    get_gbs_batches_seqlen,
    get_tensor_on_this_cp_rank,
    get_max_seqlen_within_ep,
    get_max_seqlen_within_dp,
    clear_memory,
)
from gpatch.core.models.gpt.gpt_ppo_actor_model import GptPpoActorModel
from gpatch.core.utils import print_with_rank_and_datetime


save_dict = True
def is_hpu():
    return False

def vocab_parallel_entropy_with_cp(vocab_parallel_logits: torch.Tensor, mask=None) -> torch.Tensor:
    # input: vocab_parallel_logits [b, s, vocab_size // TP_SIZE]
    if mpu.get_context_parallel_world_size() > 1:
        # entropy_unmasked [b, s]
        entropy_unmasked = _VocabParallelEntropy.apply(vocab_parallel_logits)
        output_entropy_unmasked = all_gather_to_context_parallel_region(entropy_unmasked)[:, :-1]
    else:
        output_entropy_unmasked = _VocabParallelEntropy.apply(vocab_parallel_logits)[:, :-1]

    return output_entropy_unmasked.mean() if mask is None else masked_mean(output_entropy_unmasked, mask)


class AnchorActorModel(GptPpoActorModel):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @override
    def get_actor_grpo_forward_output_and_loss_func(self, seqlen: int):

        def fwd_output_and_loss_func(seqlen, data_iterator, model):
            batches: List[Dict[str, Any]] = next(data_iterator)

            batch, fwd_kwargs = self.prepare_data_for_grpo_loss(batches, seqlen)
            for key in ["mask", "advantages", "prev_log_probs", "ref_log_probs", "target"]:
                assert key in batch
            parallel_logits = model(**fwd_kwargs)
            if isinstance(parallel_logits, tuple):
                parallel_logits = parallel_logits[0]
            assert isinstance(parallel_logits, torch.Tensor)

            def loss_func(parallel_logits):
                parallel_logits = parallel_logits.float()
                mask = batch["mask"]
                advantages = batch["advantages"]
                prev_log_probs = batch["prev_log_probs"]
                ref_log_probs = batch["ref_log_probs"]
                sample_is_anchor = batch["sample_is_anchor"]
                select_idx = batch["select_idx"]
                fix_coef = batch["fix_coef"]
                diff_coef = batch["diff_coef"]
                balance_coef = batch["balance_coef"]

                assert advantages.dtype == torch.float32
                assert prev_log_probs.dtype == torch.float32
                assert fix_coef.dtype == torch.float32
                assert diff_coef.dtype == torch.float32
                assert balance_coef.dtype == torch.float32
                target = batch["target"]

                assert not self.config.cross_entropy_loss_fusion
                parallel_logits_clone = None
                parallel_logits_clone = parallel_logits.clone()
                if self.config.cross_entropy_loss_fusion:
                    # 这里有 BUG，不要打开
                    curr_log_probs = -1 * fused_vocab_parallel_cross_entropy(
                        parallel_logits.transpose(0, 1).contiguous(),
                        target.transpose(0, 1).contiguous(),
                    ).transpose(0, 1)[:, -1]
                else:
                    curr_log_probs = from_parallel_logits_to_logprobs(
                        vocab_parallel_logits=parallel_logits, target=target)

                scaled_entropy = vocab_parallel_entropy_with_cp(parallel_logits_clone, mask)
                
                # Calculate clipped PPO surrogate loss function.
                ratios = (curr_log_probs - prev_log_probs).exp()
                ratios_clamped = ratios.clamp(1.0 - self.ratio_eps, 1.0 + self.ratio_eps)

                # ref from: https://arxiv.org/pdf/2506.14758
                if self.config.use_entropy_adv:
                    entropy_adv = torch.min(0.4 * scaled_entropy.detach(), advantages.abs() / 2.0)
                    advantages = advantages + entropy_adv
                # print_with_rank_and_datetime(f"{advantages.shape=} {ratios.shape=} {balance_coef.shape=} {scaled_entropy.shape=}")
                loss1 = -advantages * ratios * balance_coef
                loss2 = -advantages * ratios_clamped * balance_coef
                clip_max_loss = torch.maximum(loss1, loss2)
                # ref from: https://arxiv.org/pdf/1912.09729
                if self.dual_clip_ratio_c is not None:
                    loss3 = -advantages * self.dual_clip_ratio_c * balance_coef
                    clip_min_loss = torch.min(loss3, clip_max_loss)
                    actor_loss = torch.where(advantages < 0, clip_min_loss, clip_max_loss)
                else:
                    actor_loss = clip_max_loss

                actor_loss = masked_mean(actor_loss, mask)
                if not self.config.use_entropy_adv:
                    loss = actor_loss - scaled_entropy * self.entropy_bonus
                else:
                    loss = actor_loss

                with torch.no_grad():
                    ppo_ratio = masked_mean(ratios.detach(), mask)
                    ppo_ratio_pos = torch.tensor(ppo_ratio > 1.0, dtype=torch.float32,
                                                device=ppo_ratio.device)
                    ppo_ratio_clamped = masked_mean(ratios_clamped.detach(), mask)
                    scaled_entropy = scaled_entropy.detach()

                kl_loss = masked_mean(
                    calculate_kl_loss(
                        cur_log_probs=curr_log_probs,
                        ref_log_probs=ref_log_probs,
                        use_absolute_kl=False,  # todo: 看看是否有必要用 config 传入这个args， 论文没做abs
                        use_low_var_kl=True,
                        clamp_kl_loss=self.dual_clip_ratio_c is not None,
                    ),
                    mask)
                # anchor_logps = curr_log_probs[sample_is_anchor]
                anchor_logps = curr_log_probs[select_idx]
                if anchor_logps.numel() != 0:
                    # anchor_mask = mask[sample_is_anchor]
                    anchor_mask = mask[select_idx]
                    sft_loss = -1 * masked_mean(anchor_logps, anchor_mask)
                    # remove this
                    global save_dict
                    if save_dict is None:
                        save_dict = {
                            "anchor_logps": anchor_logps.detach().clone(),
                            "curr_log_probs": curr_log_probs.detach().clone(),
                            "sft_loss": sft_loss.detach().clone(),
                            "mask": mask.detach().clone(),
                            "sample_is_anchor": sample_is_anchor.detach().clone(),
                            "target": target.detach().clone(),
                            "ref_log_probs": ref_log_probs.detach().clone(),
                            "select_idx": select_idx.detach().clone(),
                        }
                        torch.save(save_dict, f"log/save_sft_loss_data_{torch.distributed.get_rank()}.pt")
                else:
                    sft_loss = torch.tensor(0.0, dtype=loss.dtype, device=loss.device)

                # loss = loss + kl_loss * self.config.grpo_kl_loss_beta + self.config.grpo_anchor_gamma * sft_loss
                loss =  fix_coef * diff_coef * (loss + kl_loss * self.config.grpo_kl_loss_beta
                                                      + self.config.grpo_anchor_gamma * sft_loss )
                reduced_actor_loss = average_losses_across_data_parallel_group([loss, kl_loss, sft_loss])

                if Version(package_info.__version__) < Version("0.12.1"):
                    bwd_loss = loss * self.config.context_parallel_size
                else:
                    bwd_loss = loss.clone()

                return (
                    bwd_loss,
                    {
                        "loss": reduced_actor_loss[0],
                        "ppo_ratio": ppo_ratio,
                        "ppo_ratio_clamped": ppo_ratio_clamped,
                        "scaled_entropy": scaled_entropy,
                        "grpo_kl_loss": reduced_actor_loss[1],
                        "sft_loss": reduced_actor_loss[2],
                        "ppo_ratio_pos": ppo_ratio_pos,
                        "fix_coef": fix_coef,
                        "diff_coef": diff_coef,
                        "balance_coef": balance_coef,
                    },
                )

            return parallel_logits, loss_func
        return partial(fwd_output_and_loss_func, seqlen)


    # 把 difficult aware 和balance相关计算挪到 gen-rm 里面了
    def prepare_data(self, batches: List[Dict[str, Any]]):
        pass_use_lst = []
        select_idx_lst = []
        assert 'balance_coef' in batches[0]
        assert 'diff_coef' in batches[0]

        for batch in batches:
            pass_use_lst.append(batch["pass_use"])
            select_idx_lst.append(batch["select_idx"])
        
        # 先临时拼成tensor
        pass_use = torch.stack(pass_use_lst)
        select_idx = torch.stack(select_idx_lst)
        
        #注意这里的逻辑是与，并且tensor不能使用and或者or进行逻辑运算。
        sample_mask = (select_idx.view(-1) != 2) & (select_idx.view(-1) != -1)
        sample_mask = torch.tensor(sample_mask, dtype=torch.float32)
        loss_fix = sample_mask.size(0) / sample_mask.sum()
        fix_coef =  sample_mask.view(-1) * loss_fix
        ppo_sampling_keep = self.config.ppo_sampling_keep

        # assert pass_use.numel() % ppo_sampling_keep == 0, f"{pass_use.numel()=} {ppo_sampling_keep=}"

        n = len(batches)
        fix_coef_chunk = torch.chunk(fix_coef, n)

        for i, batch in enumerate(batches):
            batch["fix_coef"] = fix_coef_chunk[i].squeeze()
        return batches


    def prepare_data_for_grpo_loss(
        self,
        batches: List[Dict[str, Any]],
        seqlen: int,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        non_blocking = False if is_wxacc1() else True
        tokens_l = []
        advantages_l = []
        mask_l = []
        logprobs_l = []
        ref_logprobs_l = []
        is_anchors_lst = []
        select_idx_lst = []
        fix_coef_lst = []
        diff_coef_lst = []
        balance_coef_lst = []
        for batch in batches:
            tokens_l.append(
                torch.nn.functional.pad(
                    batch['tokens'],
                    (0, seqlen - batch['tokens'].shape[-1]),
                    value=self.pad_token_id,
                ))
            advantages_l.append(
                torch.nn.functional.pad(
                    batch['advantages'],
                    (0, seqlen - 1 - batch['advantages'].shape[-1]),
                    value=0,
                ))
            mask_l.append(
                torch.nn.functional.pad(
                    batch['mask'],
                    (0, seqlen - 1 - batch['mask'].shape[-1]),
                    value=0,
                ))
            logprobs_l.append(
                torch.nn.functional.pad(
                    batch['logprobs'],
                    (0, seqlen - 1 - batch['logprobs'].shape[-1]),
                    value=0,
                ))
            ref_logprobs_l.append(
                torch.nn.functional.pad(
                    batch['ref_logprobs'],
                    (0, seqlen - 1 - batch['ref_logprobs'].shape[-1]),
                    value=0,
                ))
            is_anchors_lst.append(
                batch['sample_is_anchor']
            )
            select_idx_lst.append(
                batch["select_idx"]
            )
            fix_coef_lst.append(batch['fix_coef'])
            diff_coef_lst.append(batch['diff_coef'])
            balance_coef_lst.append(batch['balance_coef'])

        tokens = torch.stack(tokens_l).cuda(non_blocking=non_blocking)
        advantages = torch.stack(advantages_l)
        mask = torch.stack(mask_l)
        logprobs = torch.stack(logprobs_l)
        ref_logprobs = torch.stack(ref_logprobs_l)
        sample_is_anchors = torch.stack(is_anchors_lst).view(tokens.shape[0]) == 1
        select_idx_tmp = torch.stack(select_idx_lst).view(tokens.shape[0])
        select_idx = (select_idx_tmp == 2 or select_idx_tmp == 1)
        fix_coef = torch.stack(fix_coef_lst)
        diff_coef = torch.stack(diff_coef_lst)
        balance_coef = torch.stack(balance_coef_lst)
        attention_mask, _, position_ids = get_ltor_masks_and_position_ids(
            data=tokens,
            eod_token=0,  # unused
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        )

        target = tokens.detach().clone()

        # 数据先被 pad to multiple of 过了
        if self.config.context_parallel_size > 1:
            tokens = get_tensor_on_this_cp_rank(tokens, 1, key_name="tokens")
            attention_mask = get_tensor_on_this_cp_rank(attention_mask,
                                                        2,
                                                        key_name="attention_mask")
            position_ids = get_tensor_on_this_cp_rank(position_ids, 1, key_name="position_ids")

        batch = {
            "tokens": tokens,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "advantages": advantages,
            "prev_log_probs": logprobs,
            "mask": mask,
            "ref_log_probs": ref_logprobs,
            'target': target,
            "sample_is_anchor": sample_is_anchors,
            "select_idx": select_idx,
            "fix_coef": fix_coef,
            "diff_coef": diff_coef,
            "balance_coef": balance_coef,
        }
        required_keys = set()
        if parallel_state.get_pipeline_model_parallel_world_size() == 1:
            required_keys.update(batch.keys())
        else:
            required_keys.add("attention_mask")
            if parallel_state.is_pipeline_first_stage():
                required_keys.update(("tokens", "position_ids"))
            if parallel_state.is_pipeline_last_stage():
                required_keys.update(
                    ("tokens", "advantages", "mask", "prev_log_probs", "ref_log_probs",
                    'sample_is_anchor', 'target', "select_idx", "fix_coef","diff_coef",
                    "balance_coef"))
        batch = {
            key: val.cuda(non_blocking=non_blocking) if key in required_keys else None
            for key, val in batch.items()
        }

        fwd_kwargs = dict(
            input_ids=batch["tokens"],
            position_ids=batch["position_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
        )
        # clear_memory()
        return batch, fwd_kwargs

    def get_loss_and_metrics(
        self,
        batch: List[Dict[str, Any]],
        num_microbatches: int,
        forward_only: bool,
    ):
        seq_length = get_gbs_batches_seqlen(batch, self.pad_to_multi_of)
        if self.dynamic_mbs_target_seq is not None:
            seq_length = get_max_seqlen_within_dp(seq_length)
        else:
            seq_length = get_max_seqlen_within_ep(seq_length)
        dynamic_num_microbatches = 0
        dynamic_mbs = 0
        batch_size = len(batch)

        if self.dynamic_mbs_target_seq is not None:
            dynamic_mbs = self.dynamic_mbs_target_seq // seq_length * self.config.micro_batch_size
            if dynamic_mbs == 0:
                dynamic_mbs = 1
            dynamic_mbs = min(self.dynamic_mbs_limit, dynamic_mbs)
            while dynamic_mbs >= 1:
                if batch_size % dynamic_mbs == 0:
                    dynamic_num_microbatches = batch_size // dynamic_mbs
                    break
                else:
                    dynamic_mbs -= 1
            if dynamic_num_microbatches > 0:
                assert dynamic_num_microbatches * dynamic_mbs == batch_size, f"{dynamic_mbs=} {dynamic_num_microbatches=} {batch_size=} mismatch!"

        enable_dynamic_mbs = True if dynamic_num_microbatches > 0 else False
        print_with_rank_and_datetime(f"[TRAIN] {seq_length=} {batch_size=} {num_microbatches=} {enable_dynamic_mbs=} {dynamic_num_microbatches=} {dynamic_mbs=}", rank=0)

        new_batch = self.prepare_data(batch)

        data_iter = get_iterator_k_split_list(new_batch, dynamic_num_microbatches if enable_dynamic_mbs else num_microbatches)

        fwd_bwd_function = get_forward_backward_func()
        if self.use_grpo:
            forward_step_func = self.get_actor_grpo_forward_output_and_loss_func(seq_length)
        else:
            forward_step_func = self.get_actor_forward_output_and_loss_func()
        losses_reduced_per_micro_batch = fwd_bwd_function(
            forward_step_func=forward_step_func,
            data_iterator=data_iter,
            model=self.model,
            num_microbatches=dynamic_num_microbatches if enable_dynamic_mbs else num_microbatches,
            forward_only=forward_only,
            seq_length=seq_length,
            decoder_seq_length=seq_length,
            micro_batch_size=dynamic_mbs if enable_dynamic_mbs else self.config.micro_batch_size,
        )
        clear_memory()

        metrics = {}
        metrics_key = ["loss", "ppo_ratio", "ppo_ratio_clamped", "scaled_entropy", "ppo_ratio_pos",
                       "fix_coef", "diff_coef", "balance_coef"]
        if self.use_grpo:
            metrics_key += ["grpo_kl_loss"]
        if self.config.grpo_anchor_num > 0:
            metrics_key += ["sft_loss"]
        for key in metrics_key:
            if losses_reduced_per_micro_batch:
                metric_mean = torch.stack(
                    [loss_reduced[key] for loss_reduced in losses_reduced_per_micro_batch]).mean()
            else:
                metric_mean = torch.tensor(0.0, device=torch.cuda.current_device())
            torch.distributed.broadcast(metric_mean, get_last_rank())
            metrics[key] = metric_mean.cpu().item()
        return metrics["loss"], metrics