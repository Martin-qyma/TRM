# coding=utf-8
# copyright (c) 2024 tencent inc. all rights reserved.
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

import sys
import os
import re
import copy
import json
import torch
import numpy as np
from collections import defaultdict

from policy.sample2rm import rm_sentence_split
from policy.parser_gen_rm import get_pairwise_res, get_sentence_res
from policy.rm_prompt_v2 import front_rm_prompt, back_rm_prompt, system_prompt, rm_prompt_mapping, rm_prompt_num

def calculate_prm_grpo_advantages(
    per_token_rewards,
    mask,
    grpo_sampling_times=1,
    grpo_advantage_epsilon=1e-6,
    ):
    # assert mask is not None
    # per_token_rewards -> bz x grpo_sampling_times * ptr_seq

    bz, ptr_seq = per_token_rewards.shape
    num_group = bz // grpo_sampling_times
    assert num_group * grpo_sampling_times == bz

    # grouped_scores -> bz * grpo_sampling_times x ptr_seq
    grouped_scores          = per_token_rewards.reshape(num_group, -1)
    grouped_mask            = mask.reshape(num_group, -1).float()

    # this function is to avoid nan when grouped_count is 0
    def safe_grouped_mean_std(_grouped_mask):
        grouped_sum = (grouped_scores * _grouped_mask).sum(dim=1)
        grouped_count = _grouped_mask.sum(dim=1) + grpo_advantage_epsilon
        mean_grouped_rewards = (grouped_sum / grouped_count)[:, None]
        grouped_diff = grouped_scores - mean_grouped_rewards
        squared_diff = grouped_diff ** 2
        weighted_squared_diff = squared_diff * _grouped_mask
        variance = weighted_squared_diff.sum(dim=1) / (_grouped_mask.sum(dim=1) + grpo_advantage_epsilon)
        std_grouped_rewards = torch.sqrt(variance)[:, None]
        return mean_grouped_rewards, std_grouped_rewards
    mean_grouped_rewards,std_grouped_rewards = safe_grouped_mean_std(grouped_mask)
    # mean_grouped_rewards -> bz * 1
    # std_grouped_rewards -> bz * 1

    def cal_grouped_advantages(m, s):
        m = m.repeat_interleave(grpo_sampling_times, dim=0)
        s = s.repeat_interleave(grpo_sampling_times, dim=0)
        a = (per_token_rewards - m)/(s + grpo_advantage_epsilon)
        return a

    advantages = cal_grouped_advantages(mean_grouped_rewards,std_grouped_rewards)
    return advantages * mask

def make_norm_mask(
        seq_len=None,
        prompt_lengths=None,
        sequence_length=None,
        think_starts=None,
        think_ends=None,
        ans_starts=None,
        ans_ends=None,
        n_device=None,
        sample_mask=None,
    ):
    mask_answer_rm  = []
    mask_think_rm   = []
    mask_orm        = []
    for p_ei, s_ei, t_si, t_ei, a_si, a_ei in zip(prompt_lengths, sequence_length,
        think_starts, think_ends, ans_starts, ans_ends):
        think_rm                = np.zeros(seq_len, dtype=np.float32)
        answer_rm               = np.zeros(seq_len, dtype=np.float32)
        orm                     = np.zeros(seq_len, dtype=np.float32)
        answer_rm[a_si:s_ei]    = 1
        think_rm[p_ei:a_si]     = 1
        orm[p_ei:a_ei]          = 1
        mask_answer_rm.append(answer_rm)
        mask_think_rm.append(think_rm)
        mask_orm.append(orm)
    mask_answer_rm      = np.array(mask_answer_rm, dtype=np.float32)
    mask_think_rm       = np.array(mask_think_rm, dtype=np.float32)
    mask_orm            = np.array(mask_orm, dtype=np.float32)
    mask_answer_rm      = torch.tensor(mask_answer_rm, device=n_device, dtype=torch.float32)
    mask_think_rm       = torch.tensor(mask_think_rm, device=n_device, dtype=torch.float32)
    mask_orm            = torch.tensor(mask_orm, device=n_device, dtype=torch.float32)
    return mask_answer_rm, mask_think_rm, mask_orm

def post_process_score(res_dict):
    """
    Normalize and update custom rewards in the result dictionary.

    Args:
        res_dict (dict): Contains reward metrics and formatted scores.

    Updates:
        - Normalizes 'answer_length', 'correctness', 'faithfulness', and 'fmt_scores'.
        - Replaces invalid scores with weighted mean values.
    """
    custom_rewards = res_dict['custom_rewards']
    custom_rewards['answer_length'] = res_dict['answer_lens_tensor']
    custom_rewards["correctness"] = res_dict["correctness"]
    custom_rewards["faithfulness"] = res_dict["faithfulness"]
    fmt_scores = res_dict['fmt_scores']
    for k in custom_rewards:
        scores = custom_rewards[k]
        mean_score = torch.sum(fmt_scores.float() * scores) / (torch.sum(fmt_scores.float()) + 1e-6)
        scores.masked_fill_(torch.logical_not(fmt_scores), mean_score)
    custom_rewards['fmt_scores']    = fmt_scores.float()
    custom_rewards['pass_use']      = res_dict["pass_use"].float()

def get_score(output_tensor, rm_output_mask):
    rm_output_mask = rm_output_mask.to(output_tensor.device)
    # rm_output_mask = torch.logical_not(rm_output_mask)
    rm_output_mask = rm_output_mask[:, : , None]
    rm_output_mask = rm_output_mask.expand(-1, -1, output_tensor.size(2))
    output_tensor = output_tensor.masked_fill(rm_output_mask, torch.finfo(output_tensor.dtype).max)
    scores, _ = torch.min(output_tensor, dim=1)
    return scores

def get_answers(inputs, sequence_length, prompt_lengths, tokenizer, eos_token=None):
    if torch.is_tensor(inputs):
        tokens_cpu = inputs.tolist()
    else:
        tokens_cpu = inputs

    bsz = len(tokens_cpu)

    assert torch.is_tensor(sequence_length) and sequence_length.ndim == 1
    seq_len_cpu = sequence_length.tolist()

    assert torch.is_tensor(prompt_lengths) and prompt_lengths.ndim == 1
    prompt_len_cpu = prompt_lengths.tolist()
        
    resp_strs = []
    for i in range(bsz):
        resp_strs += [tokens_cpu[i][prompt_len_cpu[i]: seq_len_cpu[i]]]
    resp_strs = tokenizer._tokenizer.batch_decode(resp_strs, skip_special_tokens=False, add_special_tokens=False)
    
    thinks_starts_strs = []
    # *<think>
    thinks_ends_strs = []
    # *<think>.+
    ans_starts_strs = []
    # *<think>.+</think>.*<answer>
    ans_ends_strs = []
     # *<think>.+</think>.*

    think_lens = []
    ans_lens = []
    
    for x in resp_strs:
        if '<think>' in x and '<answer>' in x:
            ## think_answer_box 
            thinks_starts_strs += [x.split('<think>')[0] + '<think>']
            thinks_ends_strs += [thinks_starts_strs[-1] + x.split('<think>')[-1].split('</think>')[0].rstrip()]

            ans_starts_strs += [x.split('<answer>')[0] + '<answer>']
            ans_ends_strs += [ans_starts_strs[-1] + x.split('<answer>')[-1].split('</answer>')[0].rstrip()]

        elif '<think>' in x:
            ## think_box
            thinks_starts_strs += [x.split('<think>')[0] + '<think>']
            thinks_ends_strs += [thinks_starts_strs[-1] + x.split('<think>')[-1].split('</think>')[0].rstrip()]

            if '</think>' in x:
                ans_starts_strs += [x.split('</think>')[0] + '</think>']
            else:
                ans_starts_strs += [x.split('</think>')[0]]
            ans_ends_strs += [ans_starts_strs[-1] + x.split('</think>')[-1].rstrip()]

        else:
            thinks_starts_strs += ['']
            thinks_ends_strs += ['']

            ans_starts_strs += ['']
            ans_ends_strs += [x]
        if eos_token is not None and ans_ends_strs[-1].endswith(eos_token):
            ans_ends_strs[-1] = ans_ends_strs[-1][:-len(eos_token)]

        think_lens += [max(0, len(thinks_ends_strs[-1])- len(thinks_starts_strs[-1]))]
        ans_lens += [max(0, len(ans_ends_strs[-1])- len(ans_starts_strs[-1]))]

    think_starts = [prompt_len_cpu[idx] + len(item) for idx, item in 
                     enumerate(tokenizer._tokenizer(thinks_starts_strs, add_special_tokens=False).input_ids)]

    think_ends = [prompt_len_cpu[idx] + len(item) for idx, item in 
                     enumerate(tokenizer._tokenizer(thinks_ends_strs, add_special_tokens=False).input_ids)]

    ans_starts = [prompt_len_cpu[idx] + len(item) for idx, item in 
                     enumerate(tokenizer._tokenizer(ans_starts_strs, add_special_tokens=False).input_ids)]

    ans_ends = [prompt_len_cpu[idx] + len(item) for idx, item in 
                     enumerate(tokenizer._tokenizer(ans_ends_strs, add_special_tokens=False).input_ids)]

    answers = []
    for i in range(bsz):
        answers += [tokens_cpu[i][ans_starts[i]: ans_ends[i]]]
    answers = tokenizer._tokenizer.batch_decode(answers, skip_special_tokens=False, add_special_tokens=False)
    return (
        answers,
        think_starts,
        think_ends,
        ans_starts,
        ans_ends,
        think_lens,
        ans_lens,
        resp_strs,
        prompt_len_cpu,
        seq_len_cpu,
    )

def get_error_cnt(batch_merge_res_dict):
    # vs anchor
    prefer_well = [0] * len(batch_merge_res_dict)

    for idx, item in enumerate(batch_merge_res_dict):
        if item['prefer_contents'] == '[answer_A]':
            prefer_well[idx] = 2
        elif item['prefer_contents'] == '[same]':
            prefer_well[idx] = 1
    error_res_dict = {}
    error_res_dict['prefer_well'] = prefer_well
    return error_res_dict


class RMProcesser:
    def __init__(self, rm_nums=2):
        assert rm_nums == len(rm_prompt_mapping)
        self.save_rm_processer_data = True
        self.print_input_first = True
        self.rm_nums    = rm_nums
        self.tag_weight = defaultdict(lambda: 1)
        self.init_tag_weight()

    def init_tag_weight(self):
        pass

    def get_process(self, rm_id, fun_idx, rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer):
        # rm_prompt_input_ids + answers => answers_ids
        if fun_idx == 0:
            return self.process_pair_front_format(rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer)
        elif fun_idx == 1:
            return self.process_pair_back_format(rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer)
        # sentence_level reward model
        elif fun_idx == 2:
            return self.process_sentence_format(rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer)

    @torch.no_grad()
    def get_rm_combination_and_display(self, 
                                       inputs,
                                       sequence_length,
                                       prompt_lengths,
                                       kwargs,
                                       actor_tokenizer,
                                       rm_tokenizer,
                                       per_token_rewards_list,
                                       anchor_num,
                                       grpo_sampling_times,
                                       answer_types,
                                       ppo_sampling_keep,
                                       selected_way,
                                       use_difficulty_aware = False,
                                       use_sample_balance = False):
        # # Debug use
        # if self.save_rm_processer_data:
        #     if not os.path.exists("log/"):
        #         os.mkdir("log/", exist_ok=True)
        #     req_dict = {'inputs': inputs,
        #                 'sequence_length': sequence_length,
        #                 'prompt_lengths': prompt_lengths,
        #                 'kwargs': kwargs,
        #                 'per_token_rewards_list': per_token_rewards_list,
        #                 'anchor_num': anchor_num,
        #                 'grpo_sampling_times': grpo_sampling_times,}
        #     torch.save(req_dict, f"log/rm_processer_data_{torch.distributed.get_rank()}.pt")
        #     self.save_rm_processer_data = False

        n_device = inputs.device
        # get_ans
        answers, think_starts, think_ends, ans_starts, ans_ends, \
        think_lens, ans_lens, resp_strs, prompt_lengths_cpu, sequence_length_cpu = \
            get_answers(
            inputs,
            sequence_length,
            prompt_lengths,
            actor_tokenizer,
            actor_tokenizer._tokenizer.eos_token
            )

        # get_fmt
        fmt_values, fmt_scores, fmt_pass = self.get_fmt_values(inputs, 
                                    sequence_length,
                                    prompt_lengths,
                                    think_starts,
                                    think_ends,
                                    ans_starts,
                                    ans_ends,
                                    actor_tokenizer,
                                    n_device,
                                    answer_types)

        batch_merge_res_dict = []
        batch_merge_res_dict_2 = []
        # Separate the per_token_rewards_list into individual components
        front_res_list = per_token_rewards_list[0]
        back_res_list = per_token_rewards_list[1]
        sentence_res_list = per_token_rewards_list[2]
        front_text = self.decode_output(rm_tokenizer=rm_tokenizer,
                                           output_tokens=front_res_list[0].outputs[0].token_ids)
        back_text = self.decode_output(rm_tokenizer=rm_tokenizer,
                                           output_tokens=back_res_list[0].outputs[0].token_ids)
        sentence_text = self.decode_output(rm_tokenizer=rm_tokenizer,
                                           output_tokens=sentence_res_list[0].outputs[0].token_ids)

        for front_res, back_res in zip(front_res_list, back_res_list):
            front_res = self.decode_output(rm_tokenizer=rm_tokenizer,
                                           output_tokens=front_res.outputs[0].token_ids)
            back_res = self.decode_output(rm_tokenizer=rm_tokenizer,
                                          output_tokens=back_res.outputs[0].token_ids)

            merge_res_dict = get_pairwise_res(front_res, back_res)
            batch_merge_res_dict += [merge_res_dict]
        
        for sentence_res in sentence_res_list:
            sentence_res = self.decode_output(rm_tokenizer=rm_tokenizer,
                                              output_tokens=sentence_res.outputs[0].token_ids)
            merge_res_dict = get_sentence_res(sentence_res)
            batch_merge_res_dict_2 += [merge_res_dict]

        assert len(batch_merge_res_dict) == inputs.shape[0]
        assert len(batch_merge_res_dict_2) == inputs.shape[0]

        error_res_dict = get_error_cnt(batch_merge_res_dict)
        for k in error_res_dict:
            error_tensor = torch.tensor(error_res_dict[k], device=n_device, dtype=torch.float32)
            error_res_dict[k] = error_tensor.float().view(-1, 1)

        prefer_values, prefer_pass = self.get_prefer_values(inputs,
                                              answers,
                                              batch_merge_res_dict,
                                              prompt_lengths_cpu,
                                              sequence_length_cpu,
                                              actor_tokenizer,
                                              n_device)
        
        correct_values, faithful_values, report_correctness, report_faithfulness = self.get_sentence_values(inputs,   
                                            answers,
                                            batch_merge_res_dict_2,
                                            prompt_lengths,
                                            sequence_length,
                                            ans_starts,
                                            ans_ends,
                                            rm_tokenizer,
                                            n_device)

        mask_answer_rm, mask_think_rm, mask_orm = make_norm_mask(
            inputs.shape[1],
            prompt_lengths_cpu,
            sequence_length_cpu,
            think_starts, think_ends,
            ans_starts, ans_ends,
            n_device,
            sample_mask=None
        )

        f_values = prefer_values + correct_values
        f_values = torch.where(fmt_values < 0, fmt_values, f_values)

        res_dict = {}
        res_dict['f_values_org'] = f_values

        # Profile sample mask
        bz, ptr_seq = f_values.shape
        num_groups = bz // grpo_sampling_times
        if ppo_sampling_keep < grpo_sampling_times:
            # Use Advantage as DS
            sample_mask = torch.zeros((num_groups, grpo_sampling_times), dtype=mask_orm.dtype, device=n_device)

            advantages_norm = torch.norm(f_values,dim=-1,keepdim=True).view((num_groups, grpo_sampling_times))
            _, sample_indices = torch.topk(advantages_norm, k=ppo_sampling_keep, dim=-1)
            assert sample_indices.shape == (num_groups, ppo_sampling_keep)
            for group in range(num_groups):
                sample_indices[group] = sample_indices[group] + group * grpo_sampling_times
            sample_indices = sample_indices.sort()[0].view(-1)
            sample_mask_A = torch.zeros_like(sample_mask, dtype=sample_mask.dtype, device=n_device).view(-1)
            sample_mask_A[sample_indices] = 1
            sample_mask = sample_mask_A.view_as(sample_mask)
            res_dict["sample_mask"] = sample_mask.view(-1,1)
        else:
            res_dict["sample_mask"] = None

        res_dict["pass_use"]        = fmt_pass * prefer_pass

        # dummy variables (not in use for this task, ignore)
        res_dict['select_idx'] = torch.ones(num_groups, grpo_sampling_times, device=n_device).view(-1)
        res_dict['greedy_best'] = torch.ones(num_groups, grpo_sampling_times, device=n_device).view(-1)
        res_dict['diff_coef'] = torch.ones(num_groups, grpo_sampling_times, device=n_device).view(-1)
        res_dict['balance_coef'] = torch.ones(num_groups, grpo_sampling_times, device=n_device).view(-1)
        
        res_dict['mask_answer_rm'] = mask_answer_rm
        res_dict['mask_think_rm'] = mask_think_rm
        res_dict['mask_orm'] = mask_orm

        res_dict['fmt_scores']      = fmt_scores
        res_dict['fmt_values']      = fmt_values
        res_dict['prefer_values']   = prefer_values
        res_dict['correctness']     = report_correctness
        res_dict['faithfulness']    = report_faithfulness

        # calculate advantages
        f_values = calculate_prm_grpo_advantages(per_token_rewards=f_values, mask=mask_answer_rm,
                                                 grpo_sampling_times=grpo_sampling_times)
        res_dict['f_values']        = f_values.type(torch.float32)

        res_dict['answers'] = answers
        res_dict['think_starts'] = think_starts
        res_dict['think_ends'] = think_ends
        res_dict['ans_starts'] = ans_starts
        res_dict['ans_ends'] = ans_ends
        res_dict['prompt_lengths'] = prompt_lengths_cpu
        res_dict['sequence_length'] = sequence_length_cpu
        
        think_lens_tensor = torch.tensor(think_lens, device=n_device).float().view(-1, 1)
        answer_lens_tensor = torch.tensor(ans_lens, device=n_device).float().view(-1, 1)

        res_dict['think_lens_tensor'] = think_lens_tensor
        res_dict['answer_lens_tensor'] = answer_lens_tensor
        res_dict['think_lens_scores'] = torch.ones_like(think_lens_tensor)
        res_dict['custom_rewards'] = error_res_dict
        post_process_score(res_dict)
        return res_dict

    # fmt_value: 0: not care, 5: format correct, -5: format wrong
    # fmt_score: 1: format correct, 0: format wrong
    # fmt_pass: 1.0: format correct, 0.0: format wrong
    def get_fmt_values(self, inputs, 
                       sequence_length,
                       prompt_lengths,
                       think_starts,
                       think_ends,
                       ans_starts,
                       ans_ends,
                       actor_tokenizer,
                       n_device,
                       answer_types):

        tokens_cpu = inputs.tolist()
        bsz = sequence_length.shape[0]
        assert sequence_length.ndim == 1
        seq_len_cpu = sequence_length.tolist()
        prompt_len_cpu = prompt_lengths.tolist()
        resp_strs = []
        for i in range(bsz):
            resp_strs += [tokens_cpu[i][prompt_len_cpu[i]:seq_len_cpu[i]]]
        resp_strs = actor_tokenizer._tokenizer.batch_decode(
            resp_strs, 
            skip_special_tokens=False, 
            add_special_tokens=False
        )
        resp_len = inputs.shape[1]
        fmt_values_list = []
        fmt_scores = []
        fmt_pass = []
        for resp, p_ei, s_ei, t_si, t_ei, a_si, a_ei in zip(
            resp_strs, 
            prompt_len_cpu, 
            seq_len_cpu, 
            think_starts, 
            think_ends, 
            ans_starts, 
            ans_ends
        ):
            if format_correct(resp, answer_types):
                # fmt_value[p_ei : t_si] = 2
                # fmt_value[t_ei : a_si] = 2
                # fmt_value[a_ei : s_ei] = 2
                fmt_value[p_ei : s_ei] = 5
                fmt_scores += [True]
                fmt_pass.append(1.0)

            else:
                # fmt_value[p_ei : t_si] = -2
                # fmt_value[t_ei : a_si] = -2
                # fmt_value[a_ei : s_ei] = -2
                fmt_value[p_ei : s_ei] = -5
                fmt_scores += [False]
                fmt_pass.append(0.0)

            fmt_values_list += [fmt_value]
        fmt_values_list = np.array(fmt_values_list, dtype=np.float32)
        fmt_values  = torch.tensor(fmt_values_list, device=n_device, dtype=torch.float32)
        fmt_scores  = torch.tensor(fmt_scores, device=n_device, dtype=torch.float32).view(-1, 1)
        fmt_pass    = torch.tensor(fmt_pass, device=n_device, dtype=torch.float32).view(-1, 1)
        return fmt_values, fmt_scores, fmt_pass

    def get_sentence_values(self, inputs,   
                            answers,
                            batch_merge_res_dict_2,
                            prompt_lengths,
                            sequence_length,
                            ans_starts,
                            ans_ends,
                            rm_tokenizer,
                            n_device):
        seq_len = inputs.shape[1]
        sentences_list = []
        sentences_item_list = []
        for answer in answers:
            sentences = rm_sentence_split(answer)
            sentences_list += sentences
            sentences_item_list += [sentences]
        # Extract the 'org_value_end' for each sentence in the sentences_list
        sentences_org_values = [xx[1]['org_value_end'] for xx in sentences_list]

        # Tokenize the extracted values
        sentences_tokens_list = rm_tokenizer._tokenizer(
            sentences_org_values, add_special_tokens=False
        ).input_ids

        correct_value_list = []
        faithful_value_list = []
        report_correctness = []
        report_faithfulness = []
        for merge_res_dict in batch_merge_res_dict_2:
            correct = merge_res_dict['correct_score']
            faithful = merge_res_dict['faithful_score']
            if 0 in correct:
                report_correctness.append(0)
            else:
                report_correctness.append(1)
            if 0 in faithful:
                report_faithfulness.append(0)
            else:
                report_faithfulness.append(1)
        report_correctness = torch.tensor(report_correctness, device=n_device, dtype=torch.float32).view(-1, 1)
        report_faithfulness = torch.tensor(report_faithfulness, device=n_device, dtype=torch.float32).view(-1, 1)

        idx = 0
        for case_idx, (ans_start_i, ans_end_i, merge_res_dict) in enumerate(zip(ans_starts,
                                                                            ans_ends,
                                                                            batch_merge_res_dict_2)):
            faithful_value = torch.zeros([seq_len], device=n_device)
            correct_value = torch.zeros([seq_len], device=n_device)

            faithful_score = merge_res_dict['faithful_score']
            correct_score = merge_res_dict['correct_score']
    
            if len(correct_score) > len(sentences_item_list[case_idx]):
                correct_score = correct_score[:len(sentences_item_list[case_idx])]
            else:
                correct_score = correct_score + [0] * (len(sentences_item_list[case_idx]) - len(correct_score))
            
            if len(faithful_score) > len(sentences_item_list[case_idx]):
                faithful_score = faithful_score[:len(sentences_item_list[case_idx])]
            else:
                faithful_score = faithful_score + [0] * (len(sentences_item_list[case_idx]) - len(faithful_score))
            
            prefix_idx = 0
            for idy in range(len(correct_score)):
                try:
                    correct_score[idy] = int(correct_score[idy])
                    faithful_score[idy] = int(faithful_score[idy])
                except:
                    correct_score[idy] = 0
                    faithful_score[idy] = 0
                start_idx = ans_start_i + prefix_idx
                end_idx = ans_start_i + len(sentences_tokens_list[idx + idy])
                
                if correct_score[idy] == 1:
                    correct_value[start_idx:end_idx] = 1
                else:
                    correct_value[start_idx:end_idx] = -1

                if faithful_score[idy] == 1:
                    faithful_value[start_idx:end_idx] = 1
                else:
                    faithful_value[start_idx:end_idx] = -1
                prefix_idx = len(sentences_tokens_list[idx + idy])
            correct_value_list += [correct_value]
            faithful_value_list += [faithful_value]
            idx += len(sentences_item_list[case_idx])
        assert idx == len(sentences_list)

        correct_values = torch.stack(correct_value_list, dim=0)
        faithful_values = torch.stack(faithful_value_list, dim=0)
        return correct_values, faithful_values, report_correctness, report_faithfulness

    def get_prefer_values(self, inputs,
                              answers,
                              batch_merge_res_dict,
                              ans_starts,
                              ans_ends,
                              actor_tokenizer,
                              n_device,
                              ):
        prefer_value_list = []
        seq_len = inputs.shape[1]
        prefer_pass = []
        for case_idx, (ans_start_i, ans_end_i, merge_res_dict) in enumerate(zip(ans_starts,
                                                                            ans_ends,
                                                                            batch_merge_res_dict,)):
            prefer_value = torch.zeros([seq_len], device=n_device)
            prefer_res = merge_res_dict['prefer_contents']
            if prefer_res == '[answer_A]':
                prefer_value[ans_start_i: ans_end_i] = 2
                prefer_pass.append(1.0)
            elif prefer_res == '[answer_B]':
                prefer_value[ans_start_i: ans_end_i] = -2
                prefer_pass.append(0.0)
            else:
                prefer_pass.append(0.0)
            prefer_value_list += [prefer_value]
        prefer_values = torch.stack(prefer_value_list, dim=0).to(torch.float32)
        prefer_pass = torch.tensor(prefer_pass, device=n_device, dtype=torch.float32).view(-1, 1)
        return prefer_values, prefer_pass

    def process_format(self, rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer, answer_key, format_type):
        seq_len = 28 * 1024
        rm_prompt_input_ids_tmp = []
        for idx in range(len(rm_prompt_input_ids)):
            rm_prompt_input_ids_tmp.append(rm_prompt_input_ids[idx][:rm_prompt_unpadded_lens[idx]])
        rm_prompt_text = tokenizer._tokenizer.batch_decode(rm_prompt_input_ids_tmp, add_special_tokens=False)
        rm_prompt_text_new = []
        fmt_status = [True] * len(answers)

        for rm_prompt_text_item, ans in zip(rm_prompt_text, answers):
            if format_type == "sentence":
                check = rm_sentence_split(ans)
                for i in range(len(check) - 1, -1, -1):
                    sentence = check[i][-1]['org_value_end']
                    suffix = f"[第{i+1}句]\n" if sentence.endswith('\n') else f"[第{i+1}句]"
                    ans = ans.replace(sentence, f"{sentence.rstrip()}{suffix}")
            else:
                rm_prompt_text_item = rm_prompt_text_item.replace(f"{{{{{answer_key}}}}}", f"{{{answer_key}}}")
                rm_prompt_text_item = rm_prompt_text_item.format(**{answer_key: ans})

            rm_prompt_text_item = rm_prompt_text_item.replace('{', '{{').replace('}', '}}')
            rm_prompt_text_item = system_prompt.format(input=rm_prompt_text_item)
            rm_prompt_text_new.append(rm_prompt_text_item)

        rm_tokens_tmp = tokenizer._tokenizer(rm_prompt_text_new, add_special_tokens=False).input_ids
        p_r_lens_tmp = [len(ids) for ids in rm_tokens_tmp]
        rm_output_mask_tmp = []

        for i in range(len(rm_tokens_tmp)):
            if len(rm_tokens_tmp[i]) > seq_len:
                rm_tokens_tmp[i] = rm_tokens_tmp[i][-seq_len:]
                fmt_status[i] = False
            rm_output_mask_tmp.append([0] * len(rm_tokens_tmp[i]))
            p_r_lens_tmp[i] = len(rm_tokens_tmp[i])

        assert tokenizer._tokenizer.pad_token_id is not None
        rm_lens_tmp_max = max(p_r_lens_tmp)
        for i in range(len(rm_tokens_tmp)):
            to_pad = rm_lens_tmp_max - len(rm_tokens_tmp[i])
            rm_tokens_tmp[i] += [tokenizer._tokenizer.pad_token_id] * to_pad
            rm_output_mask_tmp[i] += [0] * to_pad

        return rm_tokens_tmp, p_r_lens_tmp, rm_output_mask_tmp, fmt_status

    def process_pair_front_format(self, rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer):
        return self.process_format(rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer, "answer_A", "pair")

    def process_pair_back_format(self, rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer):
        return self.process_format(rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer, "answer_B", "pair")

    def process_sentence_format(self, rm_prompt_input_ids, rm_prompt_unpadded_lens, answers, tokenizer):
        return self.process_format(
            rm_prompt_input_ids,
            rm_prompt_unpadded_lens,
            answers,
            tokenizer,
            "answer_order",
            "sentence"
        )

    def decode_output(self, rm_tokenizer, output_tokens):
        resp_text = rm_tokenizer._tokenizer.batch_decode([output_tokens],
                                                         skip_special_tokens=False)[0]
        return resp_text
