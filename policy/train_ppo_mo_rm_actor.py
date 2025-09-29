# coding=utf-8
# copyright (c) 2024 tencent inc. all rights reserved.
# xiaotaoliu@tencent.com, nrwu@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

import torch
from megatron.core import mpu
from megatron.core.enums import ModelType
from megatron_datasets.utils import get_iterator

from gpatch.core.models.gpt import (
    GptPpoGenRmClientV3,
    GptPpoSamplerClientV3,
)
from gpatch.core.parallel_state import is_mp_and_cp_head
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.transformer.spec_utils import import_module
from megatron.training import get_args
from megatron.training import get_tokenizer
from gpatch.training.global_vars import get_rm_tokenizer
from megatron.training import print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from gpatch.training.v3.ppo_actor import train_ppo_actor_v3
from megatron.training.utils import unwrap_model
from gpatch.patch_mcore import init_gpatch_for_mcore


from policy.r1_actor_mo_gen_rm_dataset import build_train_valid_test_datasets, update_epoch_and_line, DataCollator
from policy.args import get_tasks_args
from policy.ppo_sampling import filter_samplings
from policy.rl_config import RLConfig
from policy.anchor_actor_model import AnchorActorModel
from policy.rl_actor_mo_rm_trainer import RLActorTrainer
from policy.rm_prompt_v2 import rm_prompt_num, rm_prompt_mapping, rm_prompts

def get_ppo_prompt_format(args, tokenizer):
    if args.system_prompt_format is not None:
        prompt_format_1 = None
        prompt_format_2 = None
        prompt_format = """{input}"""  
        eos_token = tokenizer.eos_token
    else:
        prompt_format = "###{instruction}\n### Response:\n"
        eos_token = tokenizer.eos_token
    return prompt_format, eos_token

def model_provider(pre_process=True, post_process=True):
    args = get_args()
    use_te = args.transformer_impl == "transformer_engine"
    config = core_transformer_config_from_args(get_args(), RLConfig)

    assert args.grpo_anchor_num >= 0
    assert args.ppo_sampling_repeat >= 1
    assert args.ppo_sampling_repeat >= args.grpo_anchor_num

    if hasattr(args, "use_legacy_models"):
        assert not args.use_legacy_models
    else:
        assert args.use_mcore_models
    if args.spec is not None:
        transformer_layer_spec = import_module(args.spec)
    else:
        if args.num_experts:
            # Define the decoder block spec
            transformer_layer_spec = get_gpt_decoder_block_spec(config,
                                                                use_transformer_engine=use_te)
        else:
            # Define the decoder layer spec
            if use_te:
                transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
                    args.num_experts,
                    args.moe_grouped_gemm,
                    args.multi_latent_attention,
                    None,
                    args.moe_use_legacy_grouped_gemm,
                )
            else:
                transformer_layer_spec = get_gpt_layer_local_spec(
                    args.num_experts,
                    args.moe_grouped_gemm,
                    args.qk_layernorm,
                    args.multi_latent_attention,
                    None,
                    args.moe_use_legacy_grouped_gemm,
                )

    model = GPTModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
        rope_scaling=args.use_rope_scaling,
        seq_len_interpolation_factor=args.rotary_seq_len_interpolation_factor, # welm-19b
    )
    print_rank_0(f"model arch {model}")
    return model


def actor_provider(model, ref_model_state):
    args = get_args()

    actor_model = AnchorActorModel(
        model=model,
        ref_model_state=ref_model_state,
        unwrap_model_func=unwrap_model,
        # PPO args
        forward_micro_batch_size=args.ppo_logps_fwd_micro_batch_size,
        ppo_rollout_temperature=args.ppo_rollout_temperature,
        # SMART-PAD args
        pad_to_multi_of=args.ppo_rollout_pad_to_multiple_of,
        pad_token_id=get_tokenizer()._tokenizer.pad_token_id)

    return actor_model

def sampler_client_provider():
    args = get_args()
    tokenizer = get_tokenizer()
    cli = GptPpoSamplerClientV3(
        ep_ips=args.ppo_sampler_ips,
        ep_ports=args.ppo_sampler_ports,
        timeout=args.ppo_sampler_client_timeout,
        update_timeout=args.ppo_sampler_client_update_timeout,
        rpc_max_retries=args.grpo_rpc_max_retries,
        unwrap_model_func=unwrap_model,
        infer_engine_impl=args.infer_engine_impl,
        update_weight_max_size_mb=args.update_weight_max_size_mb,
    )
    return cli


def gen_rm_client_provider():
    args = get_args()
    assert args.use_gen_rm
    cli = GptPpoGenRmClientV3(
        ep_ips=args.ppo_gen_rm_ips,
        ep_ports=args.ppo_gen_rm_ports,
        timeout=args.ppo_gen_rm_client_timeout,
        rpc_max_retries=args.grpo_rpc_max_retries,
        unwrap_model_func=unwrap_model,
        infer_engine_impl=args.infer_engine_impl,
        ppo_value_truncate_head=args.ppo_value_truncate_head,
    )
    return cli


def train_valid_test_datasets_provider(train_val_test_num_samples):
    """Build train, valid, and test datasets."""
    args = get_args()
    tokenizer = get_tokenizer()

    print_rank_0('> building train, validation, and test datasets ...')
    prompt_format, eos_token = get_ppo_prompt_format(args, tokenizer._tokenizer)
    if isinstance(prompt_format, list):
        for sub_pt in prompt_format:
            print_rank_0(f"building dataset with sub_prompt_format {sub_pt} eos_token {eos_token}")
    else:
        print_rank_0(f"building dataset with prompt_format {prompt_format} eos_token {eos_token}")
    rm_1_prompt_format = None
    if args.rm_1_sentence:
        # 为了简化代码，在数据集里填充好。
        # FIXME
        rm_1_prompt_format = "{rm_1_prompt}"

    # 暂时只用第 0 个 rm tokenzier
    more_dataset_args = {}
    if args.rm_1_sentence:
        rm_tokenizer = get_rm_tokenizer(rm_idx=0)
        more_dataset_args["rm_tokenizer"] = rm_tokenizer

    train_ds, valid_ds, test_ds = build_train_valid_test_datasets(
        args,
        tokenizer,
        rank=torch.distributed.get_rank(),
        dp_rank=mpu.get_data_parallel_rank(),
        dp_size=mpu.get_data_parallel_world_size(),
        prompt_format=prompt_format,
        rm_prompt_formats=rm_prompts,
        eos_token=eos_token,
        **more_dataset_args)
    print_rank_0(f"> finished creating datasets ...")

    collate_fn = DataCollator(
        tokenizer=tokenizer,
        rm_tokenizer=rm_tokenizer,
        rm_nums=args.ppo_num_rm,
        seq_len=args.seq_length,
        resp_seq_len=args.ppo_resp_seq_len,
        gen_left_pad=args.gen_left_pad,
    )
    batch_size = args.ppo_rollout_micro_batch_size
    train_dataloader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=True,
        collate_fn=collate_fn,
        prefetch_factor=args.px_dataloader_prefetch_factor,
    )

    eval_dataloader = None
    if valid_ds is not None:
        eval_dataloader = torch.utils.data.DataLoader(
            valid_ds,
            batch_size=batch_size,
            num_workers=args.num_workers,
            drop_last=True,
            pin_memory=True,
            collate_fn=collate_fn,
            prefetch_factor=args.px_dataloader_prefetch_factor,
        )
    test_dataloader = None
    if test_ds is not None:
        test_dataloader = torch.utils.data.DataLoader(
            test_ds,
            batch_size=batch_size,
            num_workers=args.num_workers,
            drop_last=True,
            pin_memory=True,
            collate_fn=collate_fn,
            prefetch_factor=args.px_dataloader_prefetch_factor,
        )
    print_rank_0(f"> finished creating dataloader ...")

    return get_iterator(train_dataloader), get_iterator(eval_dataloader), get_iterator(
        test_dataloader)


def rollout_get_batch(data_iterator):
    args = get_args()
    assert is_mp_and_cp_head(), f'只有 mp_head 会走到这里'

    # Broadcast data.
    assert data_iterator is not None
    data = next(data_iterator)
    update_epoch_and_line(args.train_data_consuming_progresses, torch.distributed.get_rank(), data)

    tokens = data['input_ids']
    lpad_lens = data['lpad_lens']
    gt_label = data['gt_label']

    anchor_tokens, anchor_prompt_lens, anchor_unpadded_lens = None, None, None
    if args.grpo_anchor_num > 0:
        anchor_tokens = data['anchor_tokens'].long()
        anchor_prompt_lens = data['anchor_prompt_lens'].long()
        anchor_unpadded_lens = data['anchor_unpadded_lens'].long()
        assert not torch.all(anchor_tokens==0)
        assert anchor_tokens.shape[0] == args.grpo_anchor_num * args.ppo_rollout_micro_batch_size, \
            f"anchor_tokens shape {anchor_tokens.shape} grpo_anchor_num {args.grpo_anchor_num}"


    batch_data = {}
    # print(f'{data.keys()=}')
    for idx in range(rm_prompt_num):
        if f'rm_{idx}_input_ids' not in data:
            continue
        rm_input_ids = data[f"rm_{idx}_input_ids"].long()
        rm_unpadded_lens = data[f"rm_{idx}_unpadded_lens"].long()
        if args.ppo_sampling_repeat > 1:
            repeat_times = args.ppo_sampling_repeat
            data[f"rm_{idx}_input_ids"] = torch.repeat_interleave(rm_input_ids, repeat_times, dim=0)
            data[f"rm_{idx}_unpadded_lens"] = torch.repeat_interleave(rm_unpadded_lens,
                                                                      repeat_times, dim=0)
        batch_data.update({
            f"rm_{idx}_input_ids": data[f"rm_{idx}_input_ids"],
            f"rm_{idx}_unpadded_lens": data[f"rm_{idx}_unpadded_lens"]
        })

    lpad_lens_list = lpad_lens.tolist()
    prompt_token_ids = []
    for i in range(len(tokens)):
        # tokens_prompt 的格式是：
        # tokens_prompt = {
        #     'prompt_token_ids': [0, 114, 514, 19, 19, 810, 1, 2, 2],
        # }
        # 之所以额外套一层，是因为 vllm asyncLLM 的输入 `vllm.inputs.data.TokensPrompt` 本身就是用 dict 来表示。
        # 虽然看着觉得有点别扭，但是兼容性更好。
        prompt_token_ids.append({
            'prompt_token_ids': tokens[i][:lpad_lens_list[i]].tolist(),
        })

    batch_data.update({
        "prompt_token_ids": prompt_token_ids,
        "lpad_lens": lpad_lens,
        "gt_label": gt_label,
        "anchor_tokens": anchor_tokens,
        "anchor_prompt_lens": anchor_prompt_lens,
        "anchor_unpadded_lens": anchor_unpadded_lens,
    })
    print(f"actor: {batch_data.keys()=}")
    return batch_data


def get_actor_eos_token(args, tokenizer):
    _, actor_eos_token = get_ppo_prompt_format(args, tokenizer._tokenizer)
    if actor_eos_token is None:
        actor_eos_token = tokenizer._tokenizer.eos_token
    return actor_eos_token

if __name__ == "__main__":
    init_gpatch_for_mcore()
    train_valid_test_datasets_provider.is_distributed = True
    extra_metric_info = [
        {"key_name": "correctness", "dtype": torch.float32},
        {"key_name": "faithfulness", "dtype": torch.float32},
        {"key_name": "fmt_scores", "dtype": torch.float32},
        {"key_name": "prefer_well", "dtype": torch.float32},
        {"key_name": "answer_length", "dtype": torch.float32},
        {"key_name": "pass_use", "dtype": torch.float32},
    ]

    trainer = RLActorTrainer(extra_metric_info=extra_metric_info)
    train_ppo_actor_v3(
        trainer,
        model_provider,
        actor_provider,
        sampler_client_provider,
        None,
        gen_rm_client_provider,
        train_valid_test_datasets_provider,
        rollout_get_batch,
        filter_samplings,
        ModelType.encoder_or_decoder,
        extra_args_provider=get_tasks_args,
    )
