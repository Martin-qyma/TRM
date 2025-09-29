# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# xiaotaoliu@tencent.com, nrwu@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

import os
import sys
import copy
import uuid
from typing import Dict, List, Union, Any, Optional

from click import prompt
import torch

from megatron.training import get_args

from gpatch.training.v3.grpo_gen_rm import run_grpo_gen_rm_v3
from gpatch.patch_mcore import init_gpatch_for_mcore
from gpatch.training.global_vars import get_actor_tokenizer, get_rm_tokenizer
from gpatch.training.v3.default_model_provider import default_gen_rm_model_provider
from gpatch.core.utils import print_with_rank_and_datetime

from policy.args import get_tasks_args
from policy.mo_gen_rm_trainer import GrpoMoGenRmTrainer
from policy.rm_process import RMProcesser
from policy.rm_prompt_v2 import rm_prompt_mapping, rm_prompt_num

model_provider = default_gen_rm_model_provider


def get_sampling_params(engine):
    rm_tokenizer = get_rm_tokenizer(rm_idx=0)
    args = get_args()
    stop_at_token_id = rm_tokenizer._tokenizer.eos_token_id

    # 这里脚本需要按照 hardcode 的值设置好参数
    # temperature = 0.0
    # top_p = 1
    # top_k = -1  
    # ppo_gen_rm_resp_seq_len = 1024
    # seed = 1024
    # Create a sampling params object.
    return engine.get_sampling_params(
        n=1,  # by passing vllm async llm issues
        temperature=args.ppo_gen_rm_temperature,
        top_k=args.ppo_gen_rm_top_k if args.ppo_gen_rm_top_k > 0 else -1,
        top_p=args.ppo_gen_rm_top_p,
        max_tokens=args.ppo_gen_rm_resp_seq_len,
        stop_token_ids=[stop_at_token_id],
        seed=1024,
    )


# GEN RM：业务、算法侧的 RM generation 的 parse，这里为了简化就写了一个简单的手写规则作为 demo。
@torch.no_grad()
async def infer_rm_func(engine,
                        batch: Optional[Dict[str, Union[int, List[Any]]]]):

    actor_tokenizer = get_actor_tokenizer()
    rm_tokenizer = get_rm_tokenizer(rm_idx=0)
    args = get_args()

    # 现在的 rm_process 初始化依赖 args不能直接在 trainer 干了
    rm_process = RMProcesser(args.ppo_num_rm)

    assert not (args.use_grpo and args.ppo_grpo_reward_type == "rule_only")


    rm_idx = engine.model_index
    start_idx = sum(len(rm_prompt_mapping[i]) for i in range(rm_idx))
    for pl_idx, _ in enumerate(rm_prompt_mapping[rm_idx]):
        prompt_idx = start_idx + pl_idx
        if f'rm_{prompt_idx}_tokens' not in batch:
            print(f" {prompt_idx=} not in {engine.model_index=}")
            continue
            # 注意，要检查这个判断的 key 对不对
            # _inputs_tokens = batch['tokens']
            # _input_lengths = batch['sequence_lengths']
            # _prompt_lengths = batch['prompt_lengths']
            # _rm_output_mask = batch['rm_output_mask'] # check it in batch data
            # _fmt_status = None
        else:
            print(f" {prompt_idx=} IN {engine.model_index=}")
            # 暂时沿用老逻辑，使用特殊输入做覆盖
            _inputs_tokens = batch[f'rm_{prompt_idx}_tokens']
            _input_lengths = batch[f'rm_{prompt_idx}_sequence_lengths']
            _prompt_lengths = batch[f'rm_{prompt_idx}_prompt_lengths']
            _rm_output_mask = batch[f'rm_{prompt_idx}_output_mask']
            _fmt_status = batch[f'rm_{prompt_idx}_fmt_status']

            assert isinstance(_input_lengths, List) and _input_lengths[0].ndim == 0, \
                f'nums {len(_input_lengths)} ndim {_input_lengths[0].ndim} first seq_len {_input_lengths[0]}'
            assert isinstance(_prompt_lengths, List) and _prompt_lengths[0].ndim == 0, \
                f'nums {len(_prompt_lengths)} ndim {_prompt_lengths[0].ndim=} first prompt_len {_prompt_lengths[0]}'

            outputs = await gen_rm_func(engine, _inputs_tokens, _input_lengths, _prompt_lengths,
                                        _rm_output_mask, _fmt_status)
            assert outputs is not None
            batch[f'rm_{prompt_idx}_per_token_rewards_list'] = [outputs]
    return batch


@torch.no_grad()
async def gen_rm_func(engine,
                      tokens: List[torch.Tensor],
                      sequence_lengths: List[torch.Tensor],
                      prompt_lengths: List[torch.Tensor],
                      output_mask: List[torch.Tensor],
                      fmt_status: List[torch.Tensor]):
    args = get_args()
    sampling_params = get_sampling_params(engine)

    resp_toks_as_l = [token[:length].tolist() for token, length in zip(tokens, sequence_lengths)]

    # 可以在此处增加 log 观察 rm gen 是否符合预期。
    # 目前开源代码没有特别好的 monit rl 的手段；暂时没有找到好的 wandb 对 string 和 tensor 的 monitor 方法。
    gens = []
    for i in range(len(resp_toks_as_l)):
        # mark, 这里应该是固定 args.ppo_gen_rm_repeat == 1
        for j in range(args.ppo_gen_rm_repeat):
            tmp_sampling_params = copy.deepcopy(sampling_params)
            tmp_sampling_params.seed += i * args.ppo_gen_rm_repeat + j
            if fmt_status[i] == False:
                # 如果上游判断有问题，把这次infer看作是异常
                if args.infer_engine_impl == "vllm":
                    tmp_sampling_params.max_tokens = 16
                elif args.infer_engine_impl == "sglang":
                    tmp_sampling_params.max_new_tokens = 16
                else:
                    raise ValueError(f"Unknown infer engine impl: {args.infer_engine_impl}")
            gen = engine.async_generate({'prompt_token_ids': resp_toks_as_l[i]},
                                        tmp_sampling_params, str(uuid.uuid4().hex))
            gens.append(gen)
    gen_outputs = await engine.wait_and_get_async_generate_output(gens)

    return gen_outputs

if __name__ == "__main__":
    init_gpatch_for_mcore()
    mo_gen_rm_trainer = GrpoMoGenRmTrainer()

    run_grpo_gen_rm_v3(
        mo_gen_rm_trainer,
        model_provider,
        infer_rm_func,
        extra_args_provider=get_tasks_args,
    )
