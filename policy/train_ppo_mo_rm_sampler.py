# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# guanyouhe@tencent.com, xiaotaoliu@tencent.com, nrwu@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

import os
import sys
import copy
import uuid
from typing import List, Dict, Union, Any

import torch

from megatron.training.global_vars import get_tokenizer
from megatron.training.global_vars import get_args

from gpatch.training.v3.grpo_sampler import run_grpo_sampler_v3, GrpoSamplerV3
from gpatch.training.global_vars import get_rm_tokenizer
from gpatch.patch_mcore import init_gpatch_for_mcore
from gpatch.training.v3.default_model_provider import default_sampler_model_provider

from policy.train_ppo_mo_rm_actor import get_actor_eos_token
from policy.args import get_tasks_args
from policy.rm_process import RMProcesser, get_answers
from policy.rm_prompt_v2 import rm_prompt_mapping, rm_prompt_num


model_provider = default_sampler_model_provider


def get_sampling_params(engine, mode):
    tokenizer = get_tokenizer()
    args = get_args()
    stop_at_token_id = None
    if args.model_arch in ['qwen2-72b', 'qwen2.5-1.5b', 'qwen2.5-math-1.5b']:
        stop_at_token_id = tokenizer._tokenizer("<|endoftext|>", add_special_tokens=False).input_ids
        assert len(stop_at_token_id) == 1 and isinstance(stop_at_token_id[0], int)
        stop_at_token_id = stop_at_token_id[0]
    elif args.model_arch in ['qwq-32b', 'dsr1-distill-qwen2.5-32b']:
        stop_at_token_id = tokenizer._tokenizer.eos_token_id
    else:
        raise NotImplementedError(f"vllm sampler doesn't support {args.model_arch=}")

    # Create a sampling params object.
    if mode == 'greedy':
        temperature = 0.0
        top_p = 1
        top_k = -1
    elif mode == 'top_k':
        temperature = args.ppo_rollout_temperature
        if args.ppo_rollout_top_k != 0:
            top_k = args.ppo_rollout_top_k
            top_p = 1
        else: # 恢复top p
            temperature = args.ppo_rollout_temperature
            top_p = args.ppo_rollout_top_p
            top_k = -1
    elif mode == 'top_p':
        temperature = args.ppo_rollout_temperature
        top_p = args.ppo_rollout_top_p
        top_k = -1
    else:
        raise NotImplementedError(f"vllm sampler doesn't support {mode}")

    # Create a sampling params object.
    return engine.get_sampling_params(
        n=1,  # by passing vllm async llm issues
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_tokens=args.ppo_resp_seq_len,
        stop_token_ids=[stop_at_token_id],
        seed=args.seed,
    )

    return sampling_params


def preprocess_data(input_tokens: List[torch.Tensor],
                    sequence_lens: List[torch.Tensor],
                    prompt_lens: List[torch.Tensor],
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
    print(f"trace preprocess data {torch.distributed.get_rank()} {padded_tokens_tensor.shape} {sequence_lens_tensor.shape} {prompt_lens_tensor.shape}")
    return padded_tokens_tensor, sequence_lens_tensor, prompt_lens_tensor, padded_tokens_tensor.shape[-1]

# tokens 包括 prompt 与 output，sequence_lengths 包括 prompt 与 output。
# 如果你的 RM 和 actor 不是一个系列的 model（甚至于一个系列，但 tokenizer 略有不同），
# 很明显你需要修改你的 prompt，以及 prompt 修改后，用另一个 tokenizer tokenize 出来的结果。
# 如果你有多个 RM，修改中间的数字即可。
# 我这里写了个简化的示意（用 cpu 处理的 if/else 特定业务逻辑这里实在是不方便写）。
#
# 千万要注意的是：transformers tokenizer 有很多需要留意的 pitfalls！
# 不要相信你的直觉，一定要把结果 print 出来人工检查，增加测试！
# ```python
# rollout_batch['rm_0_tokens'] = tokens.flip(1)
# rollout_batch['rm_0_prompt_lengths'] = lpad_lens.clone()
# rollout_batch['rm_0_sequence_lengths'] = generated_sequence_lengths.clone()
# rollout_batch['rm_0_output_mask'] = None
# ```
@torch.no_grad()
async def gen_rollouts(engine, batch):
    args = get_args()
    tokenizer = get_tokenizer()
    prompt_token_ids = batch['prompt_token_ids']
    lpad_lens = batch['lpad_lens']
    gt_label = batch['gt_label']
    # anchor 相关的字段 都是 list
    anchor_tokens = batch['anchor_tokens']
    anchor_prompt_lens = batch['anchor_prompt_lens']
    anchor_unpadded_lens = batch['anchor_unpadded_lens']
    # rm_0_prompt_input_ids = batch['rm_0_prompt_input_ids']
    # rm_0_prompt_unpadded_lens = batch['rm_0_prompt_unpadded_lens']
    max_anchor_unpadded_len = anchor_unpadded_lens.max() if args.grpo_anchor_num > 0 else 0

    # 不同的序列使用不同的seed，这样保证了相同输入的生成结果随机性
    # 另外，如果有拒绝采样（不符合要求需多次采样），的情况，还得再吃修改 seed，可考虑加一个
    # time.time()。
    sampling_params_dict = {
        "greedy": get_sampling_params(engine, 'greedy'),
        "top_p": get_sampling_params(engine, 'top_p'),
        "top_k": get_sampling_params(engine, 'top_k'),
    }
    gens = []
    for i in range(len(prompt_token_ids)):
        for j in range(args.ppo_sampling_repeat):
            if j == 0: # 初始
                tmp_sampling_params = copy.deepcopy(sampling_params_dict['greedy'])
                tmp_sampling_params.seed += i * args.ppo_sampling_repeat + j
            elif j % 2 == 1:
                tmp_sampling_params = copy.deepcopy(sampling_params_dict['top_p'])
                tmp_sampling_params.seed += i * args.ppo_sampling_repeat + j
            else:
                tmp_sampling_params = copy.deepcopy(sampling_params_dict['top_k'])
                tmp_sampling_params.seed += i * args.ppo_sampling_repeat + j
            gen = engine.async_generate(prompt_token_ids[i], tmp_sampling_params,
                                        str(uuid.uuid4().hex))
            gens.append(gen)

    tokens = []
    sequence_lengths = []
    max_sequence_len = 0
    prompt_lens = []
    gt_label_list = []
    gen_outputs = await engine.wait_and_get_async_generate_output(gens)


    # ###
    # org_text:
    # encode=>decode: org_text1
    # org_text1 == org_text
    # ###

    # org_tokens:
    # decode=org_text=>encode: org_tokens1=>decode=>org_text
    # org_tokens1 != org_tokens
    # ###
    
    def refix_decode_encode_diff(output_tokens, tokenizer):
        """
        output_tokens: list
        tokenizer
        """
        output_texts = tokenizer._tokenizer.batch_decode([output_tokens], skip_special_tokens=False, add_special_tokens=False)
        refix_output_tokens = tokenizer._tokenizer(output_texts, add_special_tokens=False).input_ids[0]
        return refix_output_tokens

    for gi, gen in enumerate(gens):
        i = gi // args.ppo_sampling_repeat
        j = gi % args.ppo_sampling_repeat
        output = gen_outputs[gi]
        assert len(output.outputs) == 1
        output_tokens = list(output.outputs[0].token_ids)
        output_tokens = refix_decode_encode_diff(output_tokens, tokenizer)
        token = prompt_token_ids[i]['prompt_token_ids'] + output_tokens
        assert len(token) <= args.seq_length, f"{len(token)=} {args.seq_length=}"
        tokens.append(torch.tensor(token, dtype=torch.int64))
        sequence_lengths.append(torch.tensor(len(token), dtype=torch.int64))

        max_sequence_len = max(max_sequence_len, len(token))
        prompt_lens.append(lpad_lens[i])
        gt_label_list.append(gt_label[i])

    max_sequence_len = max(max_sequence_len, max_anchor_unpadded_len)

    bs = len(tokens)
    if args.grpo_anchor_num > 0:
        anchor_num = len(anchor_tokens)

        # 将每对 anchor 样本插入每一个 sample 的 repeated samples 后面
        num_blocks = bs // args.ppo_sampling_repeat
        # sample_is_anchor = torch.zeros((bs, 1), dtype=torch.int64, device=response_tokens.device)
        sample_is_anchor = [torch.tensor(0) for _ in range(bs)]
        # print(f"anchor log origin bs {bs} new {num_blocks} {anchor_len=} {to_pad=} {anchor_tokens.shape=} {tokens.shape=} {generated_sequence_lengths.shape} {sample_is_anchor.shape}")
        for bi in range(num_blocks):
            end = (bi + 1) * args.ppo_sampling_repeat
            start = end - args.grpo_anchor_num
            tokens[start: end, :] = anchor_tokens[bi * args.grpo_anchor_num: (bi + 1) * args.grpo_anchor_num]
            sequence_lengths[start: end] = anchor_unpadded_lens[bi * args.grpo_anchor_num: (bi + 1) * args.grpo_anchor_num]
            prompt_lens[start: end] = anchor_prompt_lens[bi * args.grpo_anchor_num: (bi + 1) * args.grpo_anchor_num]
            sample_is_anchor[start: end] = 1
    else:
        sample_is_anchor = [torch.tensor(0) for _ in range(bs)]

    rollout_batch = {
        'tokens': tokens,
        'sequence_lengths': sequence_lengths,
        'prompt_lengths': prompt_lens,
        'gt_label': gt_label_list,
        'sample_is_anchor': sample_is_anchor,
    }

    rm_processer = RMProcesser(args.ppo_num_rm)
    rm_tokenizer = get_rm_tokenizer(rm_idx=0)
    actor_eos_token = get_actor_eos_token(args, tokenizer)

    inputs_tokens, sequence_length_tensor, prompt_lengths_tensor, padded_seq_len = preprocess_data(
        rollout_batch["tokens"],
        rollout_batch['sequence_lengths'],
        rollout_batch['prompt_lengths'],
        tokenizer,
    )

    answers, *_ = get_answers(inputs_tokens, sequence_length_tensor, prompt_lengths_tensor, tokenizer, eos_token=actor_eos_token)

    ## 获取不同rm的输入
    rm_idx = 0
    rm_prompt_idx = -1
    for idx in range(rm_prompt_num):
        rm_prompt_idx += 1
        if (rm_prompt_idx >= len(rm_prompt_mapping[rm_idx])):
            rm_idx += 1
            rm_prompt_idx = 0
        if f'rm_{idx}_input_ids' not in batch:
            continue

        rm_prompt_input_ids_cpu_tmp = batch[f'rm_{idx}_input_ids'].tolist()
        rm_prompt_unpadded_lens_tmp = batch[f'rm_{idx}_unpadded_lens'].tolist()
        rm_tokens_tmp, rm_lens_tmp, rm_output_mask_tmp, fmt_status = rm_processer.get_process(
            rm_id=idx,
            fun_idx=rm_prompt_mapping[rm_idx][rm_prompt_idx],
            rm_prompt_input_ids=rm_prompt_input_ids_cpu_tmp,
            rm_prompt_unpadded_lens=rm_prompt_unpadded_lens_tmp,
            answers=answers,
            tokenizer=rm_tokenizer)

        rm_tokens_tmp = torch.as_tensor(rm_tokens_tmp, dtype=torch.int64)
        rm_prompt_unpadded_lens_tmp = torch.as_tensor(rm_prompt_unpadded_lens_tmp, dtype=torch.int64)
        rm_lens_tmp = torch.as_tensor(rm_lens_tmp, dtype=torch.int64)
        rm_output_mask_tmp = torch.as_tensor(rm_output_mask_tmp, dtype=torch.bool)
        fmt_status      = torch.as_tensor(fmt_status, dtype=torch.bool)

        rm_prompt_unpadded_lens_tmp = list(torch.unbind(rm_prompt_unpadded_lens_tmp, dim=0))
        rm_lens_tmp = list(torch.unbind(rm_lens_tmp, dim=0))
        rm_output_mask_tmp = list(torch.unbind(rm_output_mask_tmp, dim=0))
        fmt_status = list(torch.unbind(fmt_status, dim=0))

        rm_tokens_lst_tmp = []
        for i in range(len(rm_lens_tmp)):
            rm_tokens_lst_tmp.append(rm_tokens_tmp[i, :rm_lens_tmp[i]])

        rollout_batch_tmp = {f"rm_{idx}_tokens": rm_tokens_lst_tmp,
                             f"rm_{idx}_prompt_lengths": rm_prompt_unpadded_lens_tmp,
                             f"rm_{idx}_sequence_lengths": rm_lens_tmp,
                             f"rm_{idx}_output_mask": rm_output_mask_tmp,
                             f"rm_{idx}_fmt_status": fmt_status}
        rollout_batch.update(rollout_batch_tmp)
    return rollout_batch
    
if __name__ == "__main__":
    init_gpatch_for_mcore()
    grpo_sampler = GrpoSamplerV3()
    run_grpo_sampler_v3(
        grpo_sampler,
        model_provider,
        gen_rollouts,
        extra_args_provider=get_tasks_args,
    )
