# coding=utf-8
# Copyright (c) 2024 Tencent Inc. All Rights Reserved.
# nrwu@tencent.com, erikfu@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import Dict, Sequence
import copy
import itertools
import random

from datasets import load_dataset
from datasets.distributed import split_dataset_by_node
from torch.utils.data import IterableDataset as TorchIterableDataset
import datasets
import torch
import transformers

from megatron.core.datasets.megatron_tokenizer import MegatronTokenizer
from megatron_datasets.utils import print_rank_0, print_datetime
from megatron_datasets.mega_indexed_jsonl_dataset import MegaIndexedJsonlDataset
from megatron_datasets.mega_indexed_jsonl_dataset import get_epoch_and_line, update_epoch_and_line
from megatron.core.utils import divide

from policy.sample2rm import get_a_dt_fg_item
from policy.rm_prompt_v2 import rm_prompt_mapping, rm_prompt_num

def build_search_res(doc_info):
    final_search_res = []
    idx = 0
    for _, item in enumerate(doc_info):
        useful_info = []
        search_res = ""
        if "search_res" in item: 
            search_res = item["search_res"]
        elif "seacrh_res" in item:
            search_res = item["seacrh_res"]
        if search_res == "":
            continue
            
        if 'title' in item and item["title"] != "":
            title = item["title"].replace("【", "").replace("】", "")
            useful_info.append(f"标题：【{title}】")
        if 'source' in item and item["source"] != "":
            source = item["source"].replace("【", "").replace("】", "")
            useful_info.append(f"来源：【{source}】")
        if 'pub_time' in item and item["pub_time"] != "":
            pub_time = item["pub_time"].replace("【", "").replace("】", "")
            useful_info.append(f"发布时间：【{pub_time}】")
        useful_info.append(f"相关信息：{search_res}")
        single_doc = "\n".join(useful_info)
        single_doc = f"```文档[{idx}]：\n{single_doc}\n```"
        final_search_res.append(single_doc)
        idx += 1
    final_search_res = "\n\n".join(final_search_res)
    return final_search_res

def tokenize_text(tokenizer, prompt_seq_len, prompt, ppo_rollout_debug_pad_to_prompt_seq_len):
    assert tokenizer.pad_token is not None
    prompt_tokenized = tokenizer(prompt, add_special_tokens=False)
    input_ids = prompt_tokenized.input_ids
    attention_mask = prompt_tokenized.attention_mask
    unpadded_lens = len(input_ids)

    # debugging purpose only
    if ppo_rollout_debug_pad_to_prompt_seq_len and len(input_ids) < prompt_seq_len:
        # 都是 pad token id 会不均衡
        # input_ids += [tokenizer.pad_token_id] * (prompt_seq_len - len(input_ids))
        tmpi = copy.copy(input_ids)
        while len(input_ids) < prompt_seq_len:
            input_ids += tmpi
        input_ids = input_ids[-prompt_seq_len:]
        unpadded_lens = len(input_ids)

    if len(input_ids) > prompt_seq_len:
        input_ids = input_ids[-prompt_seq_len:]
        unpadded_lens = prompt_seq_len
    assert unpadded_lens > 0 and unpadded_lens == len(input_ids)
    return input_ids, unpadded_lens


@dataclass
class PpoActorDataset(TorchIterableDataset):

    def __init__(
        self,
        tokenizer,
        seq_len,
        max_position_embeddings,
        resp_seq_len,
        rollout_micro_batch_size,
        rollout_global_batch_size,
        rollout_max_prompt_len_diff,
        path_likes,
        domain_probabilities,
        domain_names,
        train_data_consuming_progresses=None,
        train=False,
        rank=0,
        dp_rank=0,
        dp_size=1,
        shuffle_buffer_size=1000,
        eval_samples=None,
        ppo_rollout_debug_pad_to_prompt_seq_len=False,
        seed=0,
        eos_token=None,
        prompt_format=None,
        rm_prompt_formats=None, # 目前只 hardcoding 了 rms[1] 的特殊规则，不过应该很容易扩展。
        rm_tokenizer=None,
    ):
        self.seq_len = seq_len
        self.max_position_embeddings = max_position_embeddings
        self.resp_seq_len = resp_seq_len
        self.rollout_micro_batch_size = rollout_micro_batch_size
        self.rollout_global_batch_size = rollout_global_batch_size
        self.rollout_max_prompt_len_diff = rollout_max_prompt_len_diff
        assert self.seq_len % self.rollout_max_prompt_len_diff == 0
        self.tokenizer = tokenizer
        self.train = train
        self.path_likes = path_likes
        self.domain_probabilities = domain_probabilities
        self.domain_names = domain_names
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.shuffle_buffer_size = shuffle_buffer_size
        self.eval_samples = eval_samples
        self.ppo_rollout_debug_pad_to_prompt_seq_len = ppo_rollout_debug_pad_to_prompt_seq_len
        self.seed = seed
        self.in_iter = False
        self.extra_buffer_for_refix = 64

        if eos_token is None:
            self.eos_token = self.tokenizer._tokenizer.eos_token
        else:
            self.eos_token = eos_token
        if prompt_format is None:
            self.prompt_format = "###{instruction}\n### Response:\n"
        else:
            self.prompt_format = prompt_format
        self.rm_prompt_formats = rm_prompt_formats
        self.rm_tokenizer = rm_tokenizer

        if self.train:
            assert self.eval_samples is None
        else:
            assert train_data_consuming_progresses is None
            assert self.eval_samples is not None and self.eval_samples > 0
            assert self.shuffle_buffer_size == 0

        self.train_data_consuming_progresses = train_data_consuming_progresses
        self.start_epoch, line = get_epoch_and_line(self.train_data_consuming_progresses, rank)
        self.underlying = MegaIndexedJsonlDataset(self.path_likes,
                                                  self.domain_probabilities,
                                                  self.domain_names,
                                                  dp_rank=self.dp_rank,
                                                  dp_size=self.dp_size,
                                                  epoch=self.start_epoch,
                                                  consumed=line,
                                                  shuffle_buffer_size=self.shuffle_buffer_size,
                                                  seed=self.seed)

    def iter_in_epoch(self, epoch, pool):
        if torch.distributed.get_rank() == 0:
            print(f'PpoActorDataset.iter_in_epoch epoch {epoch} train {self.train}')
        rng = random.Random(self.seed + epoch)
        max_fl = -1

        def process_example(example, ei):
            prompt = self.get_prompt(example, rng)
            input_ids, unpadded_lens = tokenize_text(
                self.tokenizer._tokenizer, self.seq_len - self.resp_seq_len - self.extra_buffer_for_refix, prompt,
                self.ppo_rollout_debug_pad_to_prompt_seq_len)

            gt_label = 0
            domain_type = example.get("domain_type", 0)

            # Extract anchor data for the current input
            anchor_tokens_list, anchor_unpadded_lens, anchor_prompt_lens = self.get_anchor_data(
                input_ids, unpadded_lens
            )

            o = {
                'input_ids': input_ids,
                'unpadded_lens': unpadded_lens,
                'train': self.train,
                'fl': ei,
                'gt_label': gt_label,
                'anchor_ids': anchor_tokens_list,
                'anchor_prompt_lens': anchor_prompt_lens,
                'anchor_unpadded_lens': anchor_unpadded_lens,
                "domain_type": domain_type,
            }

            if 'search_res' not in example and 'doc_list' in example:
                example['search_res'] = build_search_res(example['doc_list'])

            self.add_rm_prompts(example, o)

            pool.append(o)

        for ei, example in enumerate(self.underlying):
            process_example(example, ei)

            if len(pool) >= self.rollout_micro_batch_size:
                self.yield_batch(pool, epoch, max_fl)

                if not self.train and self.eval_yielded >= self.eval_samples:
                    self.eval_yielded = 0
                    return

    def get_prompt(self, example, rng):
        if isinstance(self.prompt_format, list):
            if rng.random() < 0.8:
                return self.prompt_format[0].format_map(example)
            else:
                return self.prompt_format[1].format_map(example)
        return self.prompt_format.format_map(example)

    def get_anchor_data(self, input_ids, unpadded_lens):
        anchor_tokens_list = [[0]]
        anchor_unpadded_lens = [1]
        anchor_prompt_lens = [1]
        return anchor_tokens_list, anchor_unpadded_lens, anchor_prompt_lens

    def add_rm_prompts(self, example, o):
        assert 'golden' in example
        golden = example['golden']
        query = example['query']
        now_time = example.get('now_time', "")
        search_res = example['search_res']
        golden_ans = example['golden']
        golden_ans = golden_ans.split('</think>')[-1].split('<answer>')[-1].split('</answer>')[0].strip()
        golden_ans, *_ = get_a_dt_fg_item(golden_ans)

        format_rule = [{'query': query, 'search_res': search_res, 'answer_B': golden_ans},
                       {'query': query, 'search_res': search_res, 'answer_A': golden_ans},
                       {'query': query, 'now_time': now_time, 'search_res': search_res}]

        rm_start_idx = 0
        for rm_i in range(len(rm_prompt_mapping)):
            for prompt_idx in rm_prompt_mapping[rm_i]:
                prompt = copy.deepcopy(self.rm_prompt_formats[prompt_idx])
                rm_prompt = prompt.format(**format_rule[prompt_idx])

                rm_front_prompt_ids, rm_front_prompt_lens = tokenize_text(
                    self.rm_tokenizer._tokenizer,
                    self.seq_len - self.resp_seq_len - self.extra_buffer_for_refix, rm_prompt,
                    self.ppo_rollout_debug_pad_to_prompt_seq_len)

                o.update({f'rm_{rm_start_idx}_input_ids': rm_front_prompt_ids,
                          f'rm_{rm_start_idx}_unpadded_lens': rm_front_prompt_lens})
                rm_start_idx += 1

    def yield_batch(self, pool, epoch, max_fl):
        pool.sort(key=lambda o: o['unpadded_lens'], reverse=True)

        diffs = [
            pool[i]['unpadded_lens'] -
            pool[i + self.rollout_micro_batch_size - 1]['unpadded_lens']
            for i in range(len(pool) - self.rollout_micro_batch_size + 1)
        ]
        for i in range(len(diffs)):
            if diffs[i] <= self.rollout_max_prompt_len_diff:
                for j in range(self.rollout_micro_batch_size):
                    o = pool.pop(i)
                    assert len(o['input_ids']) == o['unpadded_lens']
                    o['epoch'] = epoch
                    fl = o['fl']
                    del o['fl']
                    if fl > max_fl:
                        o['line'] = fl - max_fl
                        max_fl = fl
                    else:
                        assert fl != max_fl
                        o['line'] = 0
                    yield o

                if not self.train:
                    self.eval_yielded += 1
                break

    def __iter__(self):
        assert not self.in_iter
        self.in_iter = True
        self.eval_yielded = 0
        pool = []
        for epoch in itertools.count(start=self.start_epoch):
            yield from self.iter_in_epoch(epoch, pool)
            self.underlying = MegaIndexedJsonlDataset(self.path_likes,
                                                      self.domain_probabilities,
                                                      self.domain_names,
                                                      dp_rank=self.dp_rank,
                                                      dp_size=self.dp_size,
                                                      epoch=epoch + 1,
                                                      consumed=0,
                                                      shuffle_buffer_size=self.shuffle_buffer_size,
                                                      seed=self.seed)
            for x in pool:
                x['fl'] = -2
        assert False, 'never reachable'


def build_train_valid_test_datasets(args,
                                    tokenizer,
                                    rank=0,
                                    dp_rank=0,
                                    dp_size=1,
                                    prompt_format=None,
                                    rm_prompt_formats=None,
                                    eos_token=None,
                                    rm_tokenizer=None):
    train_path_likes = args.data_path
    eval_path_likes = args.px_eval_data_path
    domain_probabilities = args.px_domain_probabilities
    domain_names = args.px_train_data_domain_names
    assert args.num_workers <= 1
    assert all([dr == 1.0 for dr in args.px_retention_rates_per_domain])
    assert len(domain_names) == 1  # PpoActor 没有多个 domain 的说法
    assert len(domain_probabilities) == 1

    print_rank_0(
        f'build_train_valid_datasets train_data_consuming_progresses {args.train_data_consuming_progresses}'
    )
    train_ds = PpoActorDataset(
        tokenizer,
        args.seq_length,
        args.max_position_embeddings,
        args.ppo_resp_seq_len,
        args.ppo_rollout_micro_batch_size,
        args.ppo_rollout_global_batch_size,
        args.ppo_rollout_max_prompt_len_diff,
        train_path_likes,
        domain_probabilities,
        domain_names,
        train_data_consuming_progresses=args.train_data_consuming_progresses,
        train=True,
        rank=rank,
        dp_rank=dp_rank,
        dp_size=dp_size,
        shuffle_buffer_size=args.px_shuffle_buffer_size,
        ppo_rollout_debug_pad_to_prompt_seq_len=args.ppo_rollout_debug_pad_to_prompt_seq_len,
        seed=args.seed,
        prompt_format=prompt_format,
        rm_prompt_formats=rm_prompt_formats,
        eos_token=eos_token,
        rm_tokenizer=rm_tokenizer)
    eval_ds = None
    if eval_path_likes is not None:
        eval_samples = args.eval_iters * args.global_batch_size // dp_size
        eval_ds = PpoActorDataset(
            tokenizer,
            args.seq_length,
            args.max_position_embeddings,
            args.ppo_resp_seq_len,
            args.ppo_rollout_micro_batch_size,
            args.ppo_rollout_global_batch_size,
            args.ppo_rollout_max_prompt_len_diff,
            eval_path_likes,
            None,
            domain_names,
            train_data_consuming_progresses=None,
            train=False,
            rank=rank,
            dp_rank=dp_rank,
            dp_size=dp_size,
            shuffle_buffer_size=0,
            eval_samples=eval_samples,
            ppo_rollout_debug_pad_to_prompt_seq_len=args.ppo_rollout_debug_pad_to_prompt_seq_len,
            seed=0,
            prompt_format=prompt_format,
            rm_prompt_formats=rm_prompt_formats,
            eos_token=eos_token,
            rm_tokenizer=rm_tokenizer)
    test_ds = None
    return train_ds, eval_ds, test_ds


@dataclass
class DataCollator(object):
    tokenizer: MegatronTokenizer
    rm_tokenizer: MegatronTokenizer
    rm_nums: int
    seq_len: int  # == args.seq_length
    resp_seq_len: int
    gen_left_pad: bool

    # def __call__(self, batch):
    #     pad_token_id = self.tokenizer._tokenizer.pad_token_id
    #     rm_pad_token_id = self.rm_tokenizer._tokenizer.pad_token_id

    #     batch_lens = [item['unpadded_lens'] for item in batch]
    #     input_ids_lens = [len(item['input_ids']) for item in batch]
    #     batch_max_len = max(batch_lens)
    #     assert batch_lens == input_ids_lens, f'wtf batch_lens {batch_lens} input_ids_lens {input_ids_lens}'

    #     lpad_lens, num_lpads, anchor_tokens, anchor_unpadded_lens, anchor_prompt_lens = [], [], [], [], []
    #     for item in batch:
    #         curr_unpadded_len = item["anchor_unpadded_lens"]
    #         curr_anchor_ids_list = item['anchor_ids']
    #         if curr_unpadded_len:
    #             anchor_unpadded_lens.extend(curr_unpadded_len)
    #             anchor_prompt_lens.extend(item["anchor_prompt_lens"])
    #             anchor_tokens.extend(curr_anchor_ids_list)

    #         input_ids = item['input_ids']
    #         to_pad = batch_max_len - len(input_ids)
    #         if self.gen_left_pad:
    #             lpad_lens.append(batch_max_len)
    #             num_lpads.append(to_pad)
    #             item['input_ids'] = [pad_token_id] * to_pad + input_ids
    #         else:
    #             lpad_lens.append(len(input_ids))
    #             num_lpads.append(0)
    #             item['input_ids'] += [pad_token_id] * to_pad
    #         assert len(item['input_ids']) <= self.seq_len

    #     input_ids = torch.as_tensor([item['input_ids'] for item in batch], dtype=torch.int64)
    #     unpadded_lens = torch.as_tensor(batch_lens, dtype=torch.int64)
    #     train = torch.as_tensor([item['train'] for item in batch], dtype=torch.bool)
    #     epoch = torch.as_tensor([item['epoch'] for item in batch], dtype=torch.int64)
    #     line = torch.as_tensor([item['line'] for item in batch], dtype=torch.int64)
    #     num_lpads = torch.as_tensor(num_lpads, dtype=torch.int64)
    #     lpad_lens = torch.as_tensor(lpad_lens, dtype=torch.int64)

    #     gt_label = ([item['gt_label'] for item in batch] if isinstance(batch[0]['gt_label'], str)
    #                 else torch.as_tensor([item['gt_label'] for item in batch], dtype=torch.int64))
    #     domain_type = ([item['domain_type'] for item in batch] if isinstance(batch[0]['domain_type'], str)
    #                    else
    #     # gsm 数据集 gt 都是 int, 看是否要将 gt 设置成 float, 如果设置 float 的话， get_batch
    #     # 里 broadcast 的时候则需要用 torch.float 做广播
    #     if isinstance(batch[0]['gt_label'], str):
    #         gt_label = [item['gt_label'] for item in batch]
    #     else:
    #         gt_label = torch.as_tensor([item['gt_label'] for item in batch], dtype=torch.int64)

    #     if isinstance(batch[0]['domain_type'], str):
    #         domain_type = [item['domain_type'] for item in batch]
    #     else:
    #         domain_type = torch.as_tensor([item['domain_type'] for item in batch], dtype=torch.int64)

    #     anchor_unpadded_lens = torch.as_tensor(anchor_unpadded_lens, dtype=torch.int64)
    #     anchor_prompt_lens = torch.as_tensor(anchor_prompt_lens, dtype=torch.int64)
    #     anchor_unpadded_lens = list(torch.unbind(anchor_unpadded_lens, dim=0))
    #     anchor_prompt_lens = list(torch.unbind(anchor_prompt_lens, dim=0))

    #     ret = dict(
    #         input_ids=input_ids,
    #         unpadded_lens=unpadded_lens,
    #         num_lpads=num_lpads,
    #         lpad_lens=lpad_lens,
    #         train=train,
    #         epoch=epoch,
    #         line=line,
    #         gt_label=gt_label,
    #         anchor_tokens=anchor_tokens,
    #         anchor_prompt_lens=anchor_prompt_lens,
    #         anchor_unpadded_lens=anchor_unpadded_lens,
    #         domain_type=domain_type,
    #     )

    #     rm_pad_token_id = self.rm_tokenizer._tokenizer.pad_token_id
    #     for idx in range(rm_prompt_num):
    #         if f'rm_{idx}_input_ids' not in item:
    #             continue
    #         rm_unpadded_lens_tmp = [item[f'rm_{idx}_unpadded_lens'] for item in batch]
    #         assert rm_unpadded_lens_tmp == [len(item[f'rm_{idx}_input_ids']) for item in batch]
    #         batch_max_len = max(rm_unpadded_lens_tmp)
    #         for item in batch:
    #             to_pad = batch_max_len - len(item[f'rm_{idx}_input_ids'])
    #             item[f'rm_{idx}_input_ids'] += [rm_pad_token_id] * to_pad
    #         rm_input_ids_tmp = torch.as_tensor([item[f'rm_{idx}_input_ids'] for item in batch], dtype=torch.int64)
    #         rm_unpadded_lens_tmp = torch.as_tensor(
    #             [item[f'rm_{idx}_unpadded_lens'] for item in batch], dtype=torch.int64
    #         )
    #         ret.update({
    #             f'rm_{idx}_input_ids': rm_input_ids_tmp,
    #             f'rm_{idx}_unpadded_lens': rm_unpadded_lens_tmp,
    #         })
    #     return ret

    def __call__(self, batch):
        pad_token_id = self.tokenizer._tokenizer.pad_token_id
        batch_max_len = max(item['unpadded_lens'] for item in batch)

        def pad_input_ids(item, to_pad):
            if self.gen_left_pad:
                item['input_ids'] = [pad_token_id] * to_pad + item['input_ids']
            else:
                item['input_ids'] += [pad_token_id] * to_pad

        def process_anchor_data(item):
            if item["anchor_unpadded_lens"]:
                anchor_unpadded_lens.extend(item["anchor_unpadded_lens"])
                anchor_prompt_lens.extend(item["anchor_prompt_lens"])
                anchor_tokens.extend(item['anchor_ids'])

        anchor_tokens, anchor_unpadded_lens, anchor_prompt_lens = [], [], []
        lpad_lens, num_lpads = [], []

        for item in batch:
            process_anchor_data(item)
            to_pad = batch_max_len - len(item['input_ids'])
            pad_input_ids(item, to_pad)
            lpad_lens.append(len(item['input_ids']) if not self.gen_left_pad else batch_max_len)
            num_lpads.append(0 if not self.gen_left_pad else to_pad)

        def convert_to_tensor(key, dtype=torch.int64):
            return torch.as_tensor([item[key] for item in batch], dtype=dtype)

        input_ids = torch.as_tensor([item['input_ids'] for item in batch], dtype=torch.int64)
        unpadded_lens = convert_to_tensor('unpadded_lens')
        train = convert_to_tensor('train', dtype=torch.bool)
        epoch = convert_to_tensor('epoch')
        line = convert_to_tensor('line')
        num_lpads = torch.as_tensor(num_lpads, dtype=torch.int64)
        lpad_lens = torch.as_tensor(lpad_lens, dtype=torch.int64)

        gt_label = ([item['gt_label'] for item in batch] if isinstance(batch[0]['gt_label'], str)
                    else convert_to_tensor('gt_label'))
        domain_type = ([item['domain_type'] for item in batch] if isinstance(batch[0]['domain_type'], str)
                       else convert_to_tensor('domain_type'))

        anchor_unpadded_lens = torch.as_tensor(anchor_unpadded_lens, dtype=torch.int64)
        anchor_prompt_lens = torch.as_tensor(anchor_prompt_lens, dtype=torch.int64)

        ret = {
            'input_ids': input_ids,
            'unpadded_lens': unpadded_lens,
            'num_lpads': num_lpads,
            'lpad_lens': lpad_lens,
            'train': train,
            'epoch': epoch,
            'line': line,
            'gt_label': gt_label,
            'anchor_tokens': anchor_tokens,
            'anchor_prompt_lens': list(torch.unbind(anchor_prompt_lens)),
            'anchor_unpadded_lens': list(torch.unbind(anchor_unpadded_lens)),
            'domain_type': domain_type,
        }

        rm_pad_token_id = self.rm_tokenizer._tokenizer.pad_token_id
        for idx in range(rm_prompt_num):
            key = f'rm_{idx}_input_ids'
            if key not in batch[0]:
                continue
            rm_unpadded_lens_tmp = [item[f'rm_{idx}_unpadded_lens'] for item in batch]
            batch_max_len = max(rm_unpadded_lens_tmp)
            for item in batch:
                to_pad = batch_max_len - len(item[key])
                item[key] += [rm_pad_token_id] * to_pad
            ret.update({
                key: torch.as_tensor([item[key] for item in batch], dtype=torch.int64),
                f'rm_{idx}_unpadded_lens': torch.as_tensor(rm_unpadded_lens_tmp, dtype=torch.int64),
            })

        return ret
