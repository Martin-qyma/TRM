# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# xiaotaoliu@tencent.com, nrwu@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

import io
from typing_extensions import override

import torch

from megatron.core.models.gpt.gpt_ppo_sampler_client import SamplerFutureResult
from megatron.core.aligner_helper import (
    broadcast_2d_tensor_within_mp,
)

class AnchorSamplerFutureResult(SamplerFutureResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @override
    # get result from future
    def result_func(self):
        # if has future, load from future
        if self.sampler_future is not None:
            content = self.sampler_future.result().content
            output = torch.load(io.BytesIO(content), weights_only=False)

            response_tokens = output['response_tokens'].cuda()
            response_lengths = output['response_lengths'].cuda()
            prompt_lengths = output['prompt_lengths'].cuda()
            rewards = output['rewards']
            sample_is_anchor = output['sample_is_anchor'].cuda()

            if rewards is not None:
                rewards = rewards.cuda()
            per_token_rewards = output['per_token_rewards']
            if per_token_rewards is not None:
                per_token_rewards = per_token_rewards.cuda()
            acc_rewards = output['acc_rewards']
            fmt_rewards = output['fmt_rewards']
            ngram_rewards = output['ngram_rewards']
            think_lens = output['think_lens']
            answer_lens = output['answer_lens']
            if acc_rewards is not None:
                acc_rewards = acc_rewards.cuda()
            if fmt_rewards is not None:
                fmt_rewards = fmt_rewards.cuda()
            if ngram_rewards is not None:
                ngram_rewards = ngram_rewards.cuda()
            if think_lens is not None:
                think_lens = think_lens.cuda()
            if answer_lens is not None:
                answer_lens = answer_lens.cuda()
        # if no future, return Nones
        else:
            response_tokens = None
            response_lengths = None
            prompt_lengths = None
            rewards = None
            per_token_rewards = None
            acc_rewards = None
            fmt_rewards = None
            ngram_rewards = None
            think_lens = None
            answer_lens = None
            sample_is_anchor = None

        # broadcast to all mp ranks
        response_tokens = broadcast_2d_tensor_within_mp(response_tokens, dtype=torch.int64)
        response_lengths = broadcast_2d_tensor_within_mp(response_lengths, dtype=torch.int64)
        prompt_lengths = broadcast_2d_tensor_within_mp(prompt_lengths, dtype=torch.int64)
        rewards = broadcast_2d_tensor_within_mp(rewards, dtype=torch.float32)
        per_token_rewards = broadcast_2d_tensor_within_mp(per_token_rewards, dtype=torch.float32)
        acc_rewards = broadcast_2d_tensor_within_mp(acc_rewards, dtype=torch.float32)
        fmt_rewards = broadcast_2d_tensor_within_mp(fmt_rewards, dtype=torch.float32)
        ngram_rewards = broadcast_2d_tensor_within_mp(ngram_rewards, dtype=torch.float32)
        think_lens = broadcast_2d_tensor_within_mp(think_lens, dtype=torch.float32)
        answer_lens = broadcast_2d_tensor_within_mp(answer_lens, dtype=torch.float32)
        sample_is_anchor = broadcast_2d_tensor_within_mp(sample_is_anchor, dtype=torch.int64)

        # assert shape
        assert response_tokens.ndim == 2
        assert response_lengths.ndim == 2 and response_lengths.shape[1] == 1
        assert prompt_lengths.ndim == 2 and prompt_lengths.shape[1] == 1
        assert sample_is_anchor.ndim == 2 and sample_is_anchor.shape[1] == 1

        return {
            'response_tokens': response_tokens,
            'response_lengths': response_lengths.squeeze(1),
            'prompt_lengths': prompt_lengths.squeeze(1),
            'rewards': rewards,
            'per_token_rewards': per_token_rewards,
            'acc_rewards': acc_rewards,
            'fmt_rewards': fmt_rewards,
            'ngram_rewards': ngram_rewards,
            'think_lens': think_lens,
            'answer_lens': answer_lens,
            'sample_is_anchor': sample_is_anchor,
        }
