# copyright (c) 2025 tencent inc. all rights reserved.
# nrwu@tencent.com, xiaotaoliu@tencent.com, guanyouhe@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

from collections import defaultdict
from typing_extensions import override
from typing import List, Any, Dict, Tuple, Union
import copy

import torch
from megatron.core import mpu
from megatron.training import get_tokenizer
from megatron.training.global_vars import get_args
from megatron.core import parallel_state
from gpatch.core.ppo_helper import (
    calculate_advantages_and_returns,
    calculate_ppo_rewards,
    calculate_kl_penalty,
    create_mask,
)
from gpatch.core.aligner_helper import (
    masked_mean_list,
    masked_global_statistics_list,
    cpu_dict,
)

from gpatch.core.utils import check_rollout_batches
from gpatch.training.v3.ppo_actor import PPOActorTrainerV3
from gpatch.training.utils import print_with_rank_and_datetime
from gpatch.training.global_vars import get_actor_tokenizer, get_rm_tokenizer
from policy.rm_process import RMProcesser
from policy.rm_prompt_v2 import rm_prompt_mapping, rm_prompt_num

def postprocess_resp_dict(resp_dict, sequence_lens, padd_seq_len=None):
    for key in resp_dict.keys():
        if torch.is_tensor(resp_dict[key]):
            assert resp_dict[key].shape[0] == len(sequence_lens), f"{key}-{resp_dict[key].shape} != {len(sequence_lens)=}"
            if resp_dict[key].ndim == 2:
                if resp_dict[key].shape[-1] == padd_seq_len:
                    resp_dict[key] = [resp_dict[key][i, :sequence_lens[i]]
                                    for i in range(len(sequence_lens))]
                else:
                    assert resp_dict[key].shape[-1] == 1, f"resp_dict[key].shape {resp_dict[key].shape}"
                    resp_dict[key] = list(torch.unbind(resp_dict[key], dim=0))
            elif resp_dict[key].ndim == 1:
                resp_dict[key] = list(resp_dict[key])
            else:
                assert False, "Not implemented"

        elif isinstance(resp_dict[key], dict):
            resp_dict[key] = postprocess_resp_dict(resp_dict[key], sequence_lens, padd_seq_len)
        elif isinstance(resp_dict[key], list):
            assert len(resp_dict[key]) == len(sequence_lens)
            pass
        elif resp_dict[key] == None:
            # sample_mask is None when sampling_repeat == sampling_keep
            pass
        else:
            raise ValueError(f"Unknown key {key} {type(resp_dict)}")
    return resp_dict



def preprocess_data(input_tokens: List[torch.Tensor],
                    sequence_lens: List[torch.Tensor],
                    prompt_lens: List[torch.Tensor],
                    batch: Dict[str, Union[int, List[Any]]],
                    actor_tokenizer,
                    ):
    """
    将 List of tensor 转为 tensor
    """
    padded_tokens_tensor = torch.nn.utils.rnn.pad_sequence(
        input_tokens,
        batch_first=True,
        padding_value=actor_tokenizer._tokenizer.pad_token_id)
    sequence_lens_tensor = torch.stack(sequence_lens)
    prompt_lens_tensor = torch.stack(prompt_lens)
    #TODO: 如果需要，把 batch 里的某些 key 拿出来也做转化
    # print(f"trace preprocess data {torch.distributed.get_rank()} {padded_tokens_tensor.shape} {sequence_lens_tensor.shape} {prompt_lens_tensor.shape}")
    return padded_tokens_tensor, sequence_lens_tensor, prompt_lens_tensor, padded_tokens_tensor.shape[-1], batch


def calculate_prm_grpo_advantages(
    per_token_rewards: List[torch.Tensor],
    mask: List[torch.Tensor]=None,
    grpo_sampling_times=1,
    grpo_advantage_epsilon=1e-6,
):
    """
    """
    assert mask is not None
    
    advantages = []
    for advantage, m in zip(per_token_rewards, mask):
        assert m.ndim == 1
        adv_tensor = torch.nn.functional.pad(advantage, (0, m.shape[-1] - advantage.shape[-1]), value=0)
        advantages.append(adv_tensor * m)
    return advantages, advantages

class RLActorTrainer(PPOActorTrainerV3):

    def __init__(self, extra_metric_info=None):
        super().__init__(extra_metric_info=extra_metric_info)
        self.rm_prompt_index_mapping = rm_prompt_mapping
        self.rm_process = RMProcesser(len(self.rm_prompt_index_mapping))
    @override
    def generate_ppo_data(self, rollout_batches) -> Tuple[List[Dict[str, List[Any]]], Dict[str, float]]:
        """generate ppo specific data for training"""
        args = get_args()
        tokenizer = get_tokenizer()
        ppo_rollout_metrics = defaultdict(lambda: 0)
        num_samples = 0

        print_with_rank_and_datetime('rollout generate_ppo_data', rank=0)

        for rollout_batch in rollout_batches:
            self._process_rollout_batch(rollout_batch, args, ppo_rollout_metrics)
            num_samples += len(rollout_batch["prompt_lengths"])

        assert check_rollout_batches(rollout_batches), f"check rbs fmt error {rollout_batches=}"
        ppo_rollout_metrics = {k: v / num_samples for k, v in ppo_rollout_metrics.items()}

        self._compute_global_metrics(rollout_batches, ppo_rollout_metrics)

        if args.ppo_normalize_advantages and not args.use_grpo:
            raise NotImplemented

        return rollout_batches, cpu_dict(ppo_rollout_metrics)

    def _process_rollout_batch(self, rollout_batch, args, ppo_rollout_metrics):
        prompt_lengths = rollout_batch["prompt_lengths"]
        sequence_lengths = rollout_batch["sequence_lengths"]
        logprobs = rollout_batch["logprobs"]
        rewards = rollout_batch["rewards"]
        per_token_rewards = rollout_batch["per_token_rewards"]
        values = rollout_batch.get("values", [None])
        values = None if values[0] is None else values

        mask = create_mask(values=logprobs, prompt_lengths=prompt_lengths, sequence_lengths=sequence_lengths, dtype=rewards[0].dtype)
        rollout_batch["mask"] = mask

        if args.ppo_initial_policy_kl_penalty > 0:
            ref_logprobs = rollout_batch["ref_logprobs"]
            init_policy_kl = calculate_kl_penalty(
                log_probs_a=logprobs,
                log_probs_b=ref_logprobs,
                use_absolute_kl=args.ppo_use_absolute_kl,
            )
        else:
            init_policy_kl = torch.tensor(0, dtype=logprobs.dtype, device=logprobs.device)

        if args.use_grpo:
            advantages, returns = calculate_prm_grpo_advantages(
                per_token_rewards=per_token_rewards,
                mask=mask,
                grpo_sampling_times=args.ppo_sampling_keep,
                grpo_advantage_epsilon=args.grpo_advantage_epsilon,
            )
        else:
            rewards_with_kl = calculate_ppo_rewards(
                logprobs, rewards, None, sequence_lengths, init_policy_kl, args.ppo_initial_policy_kl_penalty
            )
            advantages, returns = calculate_advantages_and_returns(
                values=values,
                rewards=rewards_with_kl,
                discount_factor=args.ppo_discount_factor,
                gae_lambda=args.ppo_gae_lambda,
                mask=mask,
                per_token_rewards=per_token_rewards,
                per_token_rewards_factor=args.ppo_calc_adv_per_token_rewards_factor,
            )

        rollout_batch["advantages"] = advantages
        rollout_batch["returns"] = returns

        if args.ppo_initial_policy_kl_penalty > 0:
            ppo_rollout_metrics["ppo-metrics/init_policy_kl"] += masked_mean_list(init_policy_kl, mask, dim=-1).sum().item()

    def _compute_global_metrics(self, rollout_batches, ppo_rollout_metrics):
        mask_list = [mask for rollout_batch in rollout_batches for mask in rollout_batch["mask"]]

        for key in ["advantages", "returns", "values"]:
            if key not in rollout_batches[0] or rollout_batches[0][key][0] is None:
                continue

            tensor_list = [tensor for rollout_batch in rollout_batches for tensor in rollout_batch[key]]
            try:
                global_mean, global_var, min_var, max_var = masked_global_statistics_list(
                    tensor_list,
                    mask_list,
                    group=parallel_state.get_data_parallel_group(),
                )
            except Exception as e:
                print(f"error {key=} {e}")
                raise ValueError(e)

            ppo_rollout_metrics[f"ppo-metrics/global_{key}_mean"] = global_mean.item()
            ppo_rollout_metrics[f"ppo-metrics/global_{key}_std"] = global_var.sqrt().item()
            ppo_rollout_metrics[f"ppo-metrics/global_{key}_min"] = min_var.item()
            ppo_rollout_metrics[f"ppo-metrics/global_{key}_max"] = max_var.item()

    @override
    def post_process_rm_rollout_batch(self, rbs: List[Dict[str, List[Any]]]):
        args = get_args()
        actor_tokenizer = get_actor_tokenizer()
        rm_tokenizer = get_rm_tokenizer()
        for batch in rbs:
            padded_tokens_tensor, sequence_lens_tensor, prompt_lens_tensor, padd_seq_len, process_batch = preprocess_data(
                batch['tokens'],
                batch['sequence_lengths'],
                batch['prompt_lengths'],
                batch,
                actor_tokenizer,
            )
            per_token_rewards_list = []
            for prompt_idx in range(rm_prompt_num):
                if f'rm_{prompt_idx}_per_token_rewards_list' in batch:
                    per_token_rewards_list += batch[f'rm_{prompt_idx}_per_token_rewards_list']

            print(f"per_token_rewards_list length: {len(per_token_rewards_list)}")
            res_dict = self.rm_process.get_rm_combination_and_display(padded_tokens_tensor,
                                                                sequence_lens_tensor,
                                                                prompt_lens_tensor,
                                                                process_batch,
                                                                actor_tokenizer,
                                                                rm_tokenizer,
                                                                per_token_rewards_list,
                                                                args.grpo_anchor_num,
                                                                args.ppo_sampling_repeat, # 这里可能有点问题
                                                                args.answer_types,
                                                                args.ppo_sampling_keep,
                                                                args.selected_way,
                                                                args.use_difficulty_aware,
                                                                args.use_sample_balance)

            res_dict = postprocess_resp_dict(res_dict, batch['sequence_lengths'], padd_seq_len)

            rewards_ret = res_dict['custom_rewards']['prefer_well']
            per_token_rewards_ret = res_dict['f_values']
            custom_rewards = res_dict['custom_rewards']

            batch['rm_rewards'] = rewards_ret
            batch['rewards'] = rewards_ret
            batch['per_token_rewards'] = per_token_rewards_ret
            batch['diff_coef'] = res_dict['diff_coef']
            batch['balance_coef'] = res_dict['balance_coef']
            for key, value in custom_rewards.items():
                batch[key] = value
            print(f"[post_process_rm_rollout_batch] {batch.keys()=}")
            # 删掉 后面没用了，这个形状太特殊会报错
            for prompt_idx in range(rm_prompt_num):
                if f'rm_{prompt_idx}_per_token_rewards_list' in batch:
                    batch.pop(f'rm_{prompt_idx}_per_token_rewards_list')


            # 这个因为是在gen_rm之后才填入的rewards和per_token_rewards因此需要手动trunc一下
            if batch.get("per_token_rewards",
                        None) is not None and batch["per_token_rewards"][0] is not None:
                per_token_rewards = batch["per_token_rewards"]
                assert per_token_rewards[0].ndim == 1, f"ndim {per_token_rewards[0].ndim}"
                if args.ppo_value_truncate_head:
                    per_token_rewards = [ptr[1:].contiguous() for ptr in per_token_rewards]
                else:
                    per_token_rewards = [ptr[:-1].contiguous() for ptr in per_token_rewards]
                batch["per_token_rewards"] = per_token_rewards
