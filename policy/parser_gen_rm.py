# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

import sys
import os
import re
import json
import torch
import numpy as np
from collections import defaultdict
                

def get_gen_rm_answers(completion):
    idx = completion.rfind("最终偏序")
    if idx == -1:
        return {'fmt_scores': False}  # keyword not found
    start = idx + len("最终偏序")
    completion = completion[start:]
    answer_A = ["回答1", "answer1", "回答 1", "answer 1"]
    answer_B = ["回答2", "answer2", "回答 2", "answer 2"]
    for answer in answer_A:
        if answer in completion:
            return {'fmt_scores': True, 'prefer_contents': '[answer_A]'}
    for answer in answer_B:
        if answer in completion:
            return {'fmt_scores': True, 'prefer_contents': '[answer_B]'}
    return {'fmt_scores': False}

def get_pairwise_res(front_res, back_res):
    front_res_dict = get_gen_rm_answers(front_res)
    back_res_dict = get_gen_rm_answers(back_res)

    if front_res_dict['fmt_scores'] == False or back_res_dict['fmt_scores'] == False:
        return {
            'fmt_scores': False,
            'prefer_contents': '[same]',
        }
    else:
        back_res_dict_reversed = {}
        back_res_dict_reversed['fmt_scores'] = back_res_dict['fmt_scores']
        if back_res_dict['prefer_contents'] == '[answer_B]':
            back_res_dict_reversed['prefer_contents'] = '[answer_A]'
        else:
            back_res_dict_reversed['prefer_contents'] = '[answer_B]'
        merge_res_dict = {}
        merge_res_dict['fmt_scores'] = True
        if front_res_dict['prefer_contents'] == back_res_dict_reversed['prefer_contents']:
            merge_res_dict['prefer_contents'] = front_res_dict['prefer_contents']
        else:
            merge_res_dict['prefer_contents'] = ['same']

        return merge_res_dict


def get_sentence_res(reward_res):
    """
    reward_res: one answer return from reward model
    """
    merge_res_dict = {}
    # parse the answer
    reward_res = '[' + reward_res.split('[', 1)[-1]
    reward_res = reward_res.rsplit(']', 1)[0] + ']'
    fmt_score = 1
    try:
        reward_res = json.loads(reward_res, strict=False)
        if not isinstance(reward_res, list) or not all(isinstance(item, dict) for item in reward_res):
            raise ValueError("reward_res is not a valid list of dictionaries")
        
        faithful_score = []
        correct_score = []
        correct_reason = []
        for sentence in reward_res:
            faithful_score.append(sentence.get('忠实度打分', 0))
            correct_score.append(sentence.get('正确性打分', 0))
    except:
        # print("Error parsing reward_res:", reward_res)
        fmt_score = 0
        faithful_score = []
        correct_score = []

    merge_res_dict['decode_score'] = fmt_score
    merge_res_dict['faithful_score'] = faithful_score
    merge_res_dict['correct_score'] = correct_score

    return merge_res_dict
