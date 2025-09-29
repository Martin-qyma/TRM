# coding=utf-8
# copyright (c) 2024 tencent inc. all rights reserved.
# xiaotaoliu@tencent.com, nrwu@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

import sys

import torch

from megatron.core.utils import get_model_config
from megatron.core.enums import ModelType
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)

from megatron.core.transformer.spec_utils import import_module
from megatron.core.models.gpt.gpt_reward_model import GptRewardModel
from megatron.training import get_args
from megatron.training import print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.grpo_rm import run_grpo_rm
from megatron.training.utils import unwrap_model

try:
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_local_spec_hpu
    )
except ImportError:
    get_gpt_layer_local_spec_hpu = None

from policy.args import get_tasks_args
from policy.rl_config import RLConfig
from policy.mo_rm_critic_model import MoGptPpoCriticModel

# Utility function to check if the hardware is HPU (Habana Processing Unit)
def is_hpu():
    return False


@torch.no_grad()
def rm_outputs_modifier(rm_idx, output_tensor, rm_output_mask):
    # Modifier function for reward model outputs
    return output_tensor


def model_provider(pre_process=True, post_process=True):
    """
    Provides the reward model for training.

    Args:
        pre_process (bool): Whether to include pre-processing layers.
        post_process (bool): Whether to include post-processing layers.

    Returns:
        GptRewardModel: The reward model instance.
    """
    args = get_args()
    config = core_transformer_config_from_args(get_args(), RLConfig)

    # Ensure PPO sampling repeat is greater than or equal to GRPO anchor number
    assert args.ppo_sampling_repeat >= args.grpo_anchor_num

    # Ensure the correct model type is being used
    if hasattr(args, "use_legacy_models"):
        assert not args.use_legacy_models
    else:
        assert args.use_mcore_models

    # Determine the transformer layer specification based on the environment and arguments
    if args.spec is not None:
        transformer_layer_spec = import_module(args.spec)
    elif is_wxacc1():
        # HPU-specific configurations
        assert args.context_parallel_size == 1, "HPU does not support context parallel"
        if get_gpt_layer_local_spec_hpu is None:
            # Core 0.6 support
            transformer_layer_spec = get_gpt_layer_local_spec(
                args.num_experts, args.moe_grouped_gemm)
        else:
            # Core 0.8 support
            enable_fused_sdpa = args.use_fused_sdpa or args.use_fused_sdpa_with_recompute
            transformer_layer_spec = get_gpt_layer_local_spec_hpu(
                args.num_experts,
                args.moe_grouped_gemm,
                args.qk_layernorm,
                args.normalization,
                enable_fused_sdpa,
                args.moe_shared_expert_gate,
            )
    else:
        # Default transformer layer specification
        transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
            args.num_experts, args.moe_grouped_gemm)

    # Instantiate the reward model
    model = GptRewardModel(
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
        rotary_base=args.px_rope_base,
        seq_len_interpolation_factor=args.rotary_seq_len_interpolation_factor,  # welm-19b
        # Reward model-specific arguments
        output_sequence=True,
        output_scalar=False,
        use_avg_pool=args.rm_use_avg_pool,
        mask_prompt=args.ppo_rm_mask_prompt,
        num_attributes=args.rm_num_attributes,
    )
    print_rank_0(f"model arch {model}")
    return model


def critic_provider(reward_model):
    """
    Provides the critic model for training.

    Args:
        reward_model (list or None): The reward model(s) to be used by the critic.

    Returns:
        MoGptPpoCriticModel: The critic model instance.
    """
    args = get_args()
    if args.use_grpo and args.ppo_grpo_reward_type == "rule_only":
        # GRPO-specific configuration
        assert reward_model is None
        config = core_transformer_config_from_args(get_args(), RLConfig)
    else:
        # Ensure reward model is provided
        assert reward_model is not None
        assert len(reward_model) == 1
        config = get_model_config(reward_model[0])

    # Instantiate the critic model
    critic_model = MoGptPpoCriticModel(
        config=config,
        reward_model=reward_model,
        unwrap_model_func=unwrap_model,
        forward_micro_batch_size=args.ppo_logps_fwd_micro_batch_size,
        reward_running=args,
        ppo_reward_len_penalty_coef=args.ppo_reward_len_penalty_coef,
        ppo_reward_len_penalty_mean=args.ppo_reward_len_penalty_mean,
        ppo_reward_len_penalty_std=args.ppo_reward_len_penalty_std,
        rm_outputs_modifier=rm_outputs_modifier if args.rm_1_sentence else None,
        rm_output_sequence=args.rm_output_sequence,
        rm_output_scalar=args.rm_output_scalar,
    )
    return critic_model

if __name__ == "__main__":
    # Entry point for running GRPO with reward model and critic
    run_grpo_rm(
        model_provider,
        ModelType.encoder_or_decoder,
        extra_args_provider=get_tasks_args,
        critic_provider=critic_provider,
    )
