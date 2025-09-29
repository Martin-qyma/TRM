# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# xiaotaoliu@tencent.com, nrwu@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

# Import necessary libraries and modules
import multi_device.platform
from typing import Union, List
import argparse
import math
from torch import Tensor
import torch
import torch.nn.functional as F
from megatron.core.models.gpt import GptPpoCriticModel
from megatron.core.device_type import is_hpu
from megatron.training import get_tokenizer, get_rm_tokenizer, get_actor_tokenizer

from megatron.core import mpu, parallel_state
from megatron.core.aligner_helper import broadcast_2d_tensor_within_pp, broadcast_2d_tensor_within_mp
from megatron.core.models.gpt.gpt_reward_model import StateDictState
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.utils import divide
from megatron.core.utils import get_model_config
from megatron.core.aligner_helper import (
    swap_dict,
    get_ltor_masks_and_position_ids,
    get_iterator_k_split,
    masked_mean,
    get_last_rank,
    average_losses_across_data_parallel_group,
)

from megatron.core.aligner_helper import broadcast_2d_tensor_within_pp, broadcast_2d_tensor_within_mp
from megatron.core.parallel_state import (
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_src_rank,
    get_model_parallel_group,
    get_model_parallel_src_rank,
    get_pipeline_model_parallel_world_size,
    get_pipeline_model_parallel_last_rank,
    get_pipeline_model_parallel_group,
    get_model_and_context_parallel_group,
    get_model_and_context_parallel_src_rank,
    get_model_parallel_with_cp_src_rank,
)

# Function to broadcast a tensor across a group of devices
def broadcast_kd_tensor(tensor, src, group, dim_num, dtype=torch.float32):
    """Broadcast any 2d tensor from the src rank to every other rank in the given group.
    All the ranks that send or receive data must call this function."""
    if torch.distributed.get_rank() == src:
        assert tensor.ndim == dim_num, f"tensor dims is not {dim_num} but is {tensor.ndim} with shape {tensor.shape}"
        tensor = tensor.cuda().to(dtype)
        input_info = []
        for i in range(dim_num):
            input_info += [tensor.size(i)]
            
        input_info_tensor = torch.tensor(input_info,
                                         dtype=torch.float32,
                                         device=torch.cuda.current_device())

        # Broadcast tensor metadata and data
        torch.distributed.broadcast(input_info_tensor, src, group)
        torch.distributed.broadcast(tensor, src, group)
    else:
        input_info_tensor = torch.empty(dim_num, dtype=torch.float32, device=torch.cuda.current_device())
        torch.distributed.broadcast(input_info_tensor, src, group)

        dims = []
        for i in range(dim_num):
            dims += [int(input_info_tensor[i].item())]
        
        tensor = torch.empty(*dims, dtype=dtype, device=torch.cuda.current_device())
        torch.distributed.broadcast(tensor, src, group)
    return tensor

# Wrapper function to broadcast tensor within model parallel group
def broadcast_kd_tensor_within_mp(tensor, dim_num, dtype=torch.float32):
    group = get_model_parallel_group()
    if torch.distributed.get_world_size(group) > 1:
        return broadcast_kd_tensor(tensor, get_model_parallel_src_rank(), group, dim_num, dtype=dtype)
    return tensor

# Wrapper function to broadcast tensor within pipeline parallel group
def broadcast_kd_tensor_within_pp(tensor, dim_num, dtype=torch.float32):
    if get_pipeline_model_parallel_world_size() > 1:
        return broadcast_kd_tensor(
            tensor,
            get_pipeline_model_parallel_last_rank(),
            get_pipeline_model_parallel_group(),
            dim_num,
            dtype=dtype,
        )
    return tensor

from megatron.core.models.gpt.gpt_reward_model import StateDictState

# Custom GPT PPO Critic Model with additional reward model processing
class MoGptPpoCriticModel(GptPpoCriticModel):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rm_process = RMProcesser()  # Reward model processor
        self.rm_tokenizer = get_rm_tokenizer(rm_idx=1)  # Reward model tokenizer

    # Internal function to infer reward model outputs
    def _infer_rm(self,
                  inputs=None,
                  sequence_length=None,
                  prompt_lengths=None,
                  rm_output_mask=None,
                  **kwargs):
        def process_rm(rm_idx):
            nonlocal per_token_rewards_list, exceeded
            self._load_rm(rm_idx)

            if f'rm_{rm_idx}_inputs' not in kwargs:
                _inputs = inputs
                _sequence_length = sequence_length
                _prompt_lengths = prompt_lengths
                _rm_output_mask = rm_output_mask
            else:
                _inputs = kwargs[f'rm_{rm_idx}_inputs']
                _sequence_length = kwargs[f'rm_{rm_idx}_sequence_lengths']
                _prompt_lengths = kwargs[f'rm_{rm_idx}_prompt_lengths']
                _rm_output_mask = kwargs[f'rm_{rm_idx}_output_mask']

                if _sequence_length.ndim == 3:
                    _sequence_length = _sequence_length[:, :, 0]
                if _prompt_lengths.ndim == 3:
                    _prompt_lengths = _prompt_lengths[:, :, 0]

            # Perform inference for the reward model
            ts, per_token_rewards, exceeded = self.infer(
                inputs=_inputs,
                sequence_length=_sequence_length,
                prompt_lengths=_prompt_lengths,
                rm_output_mask=_rm_output_mask)

            if is_mp_head and per_token_rewards is not None:
                per_token_rewards_list.append(per_token_rewards)

        rewards_ret, per_token_rewards_ret, exceeded = None, None, None
        is_mp_head = mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0
        per_token_rewards_list = []

        # Process reward models if not using GRPO with rule-only rewards
        if not (self.config.use_grpo and self.config.ppo_grpo_reward_type == "rule_only"):
            assert self.model is not None
            for rm_idx in range(len(self.rm_state_dicts)):
                process_rm(rm_idx)
        else:
            self.loaded_state_dict = StateDictState.REWARD

        if is_mp_head:
            # Combine and display reward model outputs
            res_dict = self.rm_process.get_rm_combination_and_display(
                inputs, sequence_length, prompt_lengths, kwargs,
                self.rm_tokenizer, per_token_rewards_list,
                self.config.grpo_anchor_num, self.config.ppo_sampling_repeat
            )
            rewards_ret = res_dict['custom_rewards']['qda_pair_total_scores']
            per_token_rewards_ret = res_dict['f_values']
            custom_rewards = res_dict['custom_rewards']
        else:
            # Default custom rewards for non-head ranks
            custom_rewards = {
                'da_sent_scores': None, 'a_dt_scores': None, 'qd_conflict_scores': None,
                'qda_conflict_scores': None, 'qda_pair_use_scores': None, 'qda_pair_read_scores': None,
                'qda_pair_total_scores': None, 'think_lens_tensor': None, 'answer_lens_tensor': None,
            }

        return rewards_ret, per_token_rewards_ret, exceeded, custom_rewards

    # Main inference function for the critic model
    def infer(
        self,
        inputs: Union[List[str], List[List[int]]] = None,
        sequence_length: torch.Tensor = None,
        prompt_lengths: torch.Tensor = None,
        rm_output_mask: torch.Tensor = None,
    ):
        def prepare_tensors():
            nonlocal context_tokens_tensor, context_length_tensor, prompt_lengths, exceeded
            exceeded = [False for _ in range(inputs.shape[0])]
            context_tokens_tensor = inputs.clone().detach().cuda()
            context_length_tensor = sequence_length.clone().detach().cuda()
            prompt_lengths = prompt_lengths.clone().detach().cuda()

        def broadcast_tensors():
            nonlocal context_tokens_tensor, context_length_tensor, prompt_lengths, rm_output_mask
            # Broadcast tensors across model parallel group
            context_length_tensor = broadcast_2d_tensor_within_mp(context_length_tensor, dtype=torch.int64).squeeze(-1)
            prompt_lengths = broadcast_2d_tensor_within_mp(prompt_lengths, dtype=torch.int64).squeeze(-1)
            rm_output_mask = broadcast_2d_tensor_within_mp(rm_output_mask, dtype=torch.bool)
            context_tokens_tensor = broadcast_2d_tensor_within_mp(context_tokens_tensor, dtype=torch.int64)

        def process_fwd_step():
            nonlocal rewards, per_token_rewards
            # Perform forward step for the model
            fwd_step_rets = self.forward_step(
                batches,
                num_microbatches,
                self.forward_micro_batch_size,
                sequence_length,
            )
            if parallel_state.is_pipeline_last_stage():
                rewards = torch.cat([each['value_or_reward'] for each in fwd_step_rets]) if fwd_step_rets else None
                if 'per_token_reward' in fwd_step_rets[0]:
                    per_token_rewards = torch.cat([each['per_token_reward'] for each in fwd_step_rets])
                    per_token_rewards.mul_(self.ppo_reward_scalings[self.loaded_rm_idx])
                if self.loaded_state_dict == StateDictState.REWARD:
                    rewards.mul_(self.ppo_reward_scalings[self.loaded_rm_idx])

        exceeded, context_tokens_tensor, context_length_tensor = None, None, None
        is_mp_head = mpu.is_pipeline_first_stage() and mpu.get_tensor_model_parallel_rank() == 0

        if is_mp_head:
            # Ensure inputs and sequence lengths are valid
            assert sequence_length is not None and isinstance(inputs, torch.Tensor)
            assert isinstance(sequence_length, torch.Tensor) and torch.is_tensor(prompt_lengths)
            prepare_tensors()

        broadcast_tensors()

        batch_size = context_tokens_tensor.shape[0]
        sequence_length = context_tokens_tensor.shape[1]
        batches = [context_tokens_tensor, context_length_tensor, prompt_lengths, rm_output_mask]
        num_microbatches = divide(batch_size, self.forward_micro_batch_size)
        batches = get_iterator_k_split(batches, num_microbatches)

        rewards, per_token_rewards = None, None
        process_fwd_step()

        # Broadcast results across pipeline parallel group
        rewards = broadcast_2d_tensor_within_pp(rewards)
        per_token_rewards = broadcast_kd_tensor_within_pp(per_token_rewards, 3)

        if self.loaded_state_dict == StateDictState.CRITIC:
            assert per_token_rewards is None
        return rewards, per_token_rewards, exceeded

    # Load reward model state dictionary
    def _load_rm(self, index):
        assert index < len(self.rm_state_dicts)
        unwrapped_model = self.unwrap_model_func(self.model)[0]

        def set_flags(output_sequence, output_scalar):
            self.set_output_sequence_flag(unwrapped_model, output_sequence)
            self.set_output_scalar_flag(unwrapped_model, output_scalar)

        if self.use_grpo and len(self.rm_state_dicts) == 1:
            self.loaded_rm_idx = 0
            output_sequence = self.rm_output_sequence[index] == 1 if self.rm_output_sequence else False
            output_scalar = self.rm_output_scalar[index] == 1 if self.rm_output_scalar else True
            set_flags(output_sequence, output_scalar)
            self.loaded_state_dict = StateDictState.REWARD
            return

        self.loaded_rm_idx = index
        if self.loaded_state_dict == StateDictState.CRITIC:
            self.cpu_state_dict = swap_dict(unwrapped_model, self.rm_state_dicts[self.loaded_rm_idx])
        else:
            swap_dict(unwrapped_model, self.rm_state_dicts[self.loaded_rm_idx], offload_onto_cpu=False)

        output_sequence = self.rm_output_sequence[index] == 1 if self.rm_output_sequence else False
        output_scalar = self.rm_output_scalar[index] == 1 if self.rm_output_scalar else True
        set_flags(output_sequence, output_scalar)
        self.loaded_state_dict = StateDictState.REWARD

    # Get forward function for output-only processing
    def get_forward_output_only_func(self):

        def fwd_output_only_func(batch, model):
            (
                tokens,
                length,
                prompt_lengths,
                rm_output_mask,
            ) = next(batch)
            tokens = tokens.cuda()
            if rm_output_mask is not None:
                rm_output_mask = rm_output_mask.cuda()
            attention_mask, _, position_ids = get_ltor_masks_and_position_ids(
                tokens,
                0,  # unused
                False,
                False,
                False,
            )

            # Forward pass through the model
            output_tensor = model(tokens, length, position_ids,
                                  attention_mask, prompt_lengths, return_attributes=True)

            if parallel_state.is_pipeline_last_stage() and self.rm_outputs_modifier is not None:
                output_tensor = self.rm_outputs_modifier(self.loaded_rm_idx, output_tensor, rm_output_mask)

            def id_func(output_tensor):
                # Handle different output tensor formats based on state
                if self.loaded_state_dict == StateDictState.CRITIC:
                    # Critic outputs
                    assert torch.is_tensor(output_tensor)
                    return output_tensor, {
                        "value_or_reward": output_tensor.detach().clone(),
                    }
                else:
                    # Reward model outputs
                    assert self.loaded_state_dict == StateDictState.REWARD
                    if torch.is_tensor(output_tensor):
                        if output_tensor.shape[1] == 1:
                            # Scalar rewards
                            return output_tensor, {
                                "value_or_reward": output_tensor.detach().clone(),
                            }
                        else:
                            # Per-token rewards
                            zw = torch.zeros((output_tensor.shape[0], 1),
                                             dtype=output_tensor.dtype,
                                             device=output_tensor.device)
                            return output_tensor, {
                                "value_or_reward": zw,
                                "per_token_reward": output_tensor.detach().clone(),
                            }
                    else:
                        # Tuple of scalar and per-token rewards
                        assert isinstance(output_tensor, tuple) and len(output_tensor) == 2
                        output_seq, output_scalar = output_tensor
                        return output_scalar, {
                            "value_or_reward": output_scalar.detach().clone(),
                            "per_token_reward": output_seq.detach().clone(),
                        }

            return output_tensor, id_func

        return fwd_output_only_func