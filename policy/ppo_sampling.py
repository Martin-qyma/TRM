# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

from typing import List, Dict, Any
import torch
from megatron.training import print_rank_0


def test(args, rollout_batches: List[Dict[str, List[Any]]]):
    for rb in rollout_batches:
        # assert len(rb) == 8
        for k in rb.keys():
            rb[k] = rb[k][:args.ppo_sampling_keep]


def best_and_worst(args, rollout_batches: List[Dict[str, List[Any]]]):
    for rb in rollout_batches:
        # assert len(rb) == 8
        rewards = torch.cat(rb["rewards"]).view(-1)
        max_ind = torch.argmax(rewards).item()
        min_ind = torch.argmin(rewards).item()
        for k in rb.keys():
            rb[k] = [rb[k][max_ind], rb[k][min_ind]]


def full_use(args, rollout_batches: List[Dict[str, List[Any]]]):
    pass


def pods(args, rollout_batches: List[Dict[str, List[Any]]]):
    for rb_i, rb in enumerate(rollout_batches):
        assert isinstance(rb['select_idx'], List) and torch.is_tensor(rb['select_idx'][0]) \
            and rb['select_idx'][0].ndim == 1 and rb['select_idx'][0].shape[-1] == 1
        select_idx_tensor = torch.stack(rb['select_idx'])
        pods_indices = torch.where(select_idx_tensor != -1)[0]
        print_rank_0(f'[CW] rb {rb_i} pods_indices {pods_indices.tolist()}')
        for k, v in rb.items():
            if isinstance(v, list):
                rb[k] = [v[i] for i in pods_indices]
            else:
                raise ValueError(f'type of value {type(v)}')


def filter_samplings(args, rollout_batches):
    if args.ppo_sampling_keeping_strategy == 'test':
        test(args, rollout_batches)
    elif args.ppo_sampling_keeping_strategy == 'best-and-worst':
        best_and_worst(args, rollout_batches)
    elif args.ppo_sampling_keeping_strategy == 'all':
        full_use(args, rollout_batches)
    elif args.ppo_sampling_keeping_strategy == 'pods':
        pods(args, rollout_batches)
    else:
        raise NotImplementedError(f'wtf')
