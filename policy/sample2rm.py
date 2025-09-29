# coding=utf-8
# copyright (c) 2024 tencent inc. all rights reserved.
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

import re
import copy
from policy.mk_parser import get_text2struct

# Function to determine the main sentence pattern based on regex matching
def get_main_sent_pattern(sent):
    p1 = r"^\d+."
    p2 = r"^#"
    p3 = r"^\*\*\d+."
    p4 = r"^- \*\*"
    p5 = r".+：$"
    p6 = r".+:$"
    for p in [p1, p2, p3, p4, p5, p6]:
        if re.match(p, sent):
            return p

# Function to split sentences and structure them with labels
def rm_sentence_split(answer):
    def process_sentence_group(sentences, idx, org_value, sub_sent, main_p):
        while idx < len(sentences):
            sent = sentences[idx]
            raw_sent = sent
            sent = sent.strip()
            if len(sub_sent) >= 25 or sent == "" or re.match(main_p, sent):
                break
            org_value += raw_sent
            sub_sent += f"{sent}  "
            idx += 1
        return sub_sent.strip(), org_value, idx

    def add_sentence(sent, org_value, tmp, tmp_value):
        tmp.append(sent)
        tmp_value.append(copy.deepcopy(org_value))

    sentences = re.split('(?<=[!?;。；！？\n])', answer)
    tmp, tmp_value = [], []
    idx, org_value = 0, ""

    pattern1 = r"^\d+.|^#|^\*\*\d+.|^- \*\*"
    pattern2 = r".+：$|.+:$"

    while idx < len(sentences):
        sent = sentences[idx]
        org_value += sent
        sent = sent.strip()
        if sent == "":
            idx += 1
            continue

        if re.match(pattern1, sent) or re.match(pattern2, sent):
            sub_sent = f"{sent}  "
            main_p = get_main_sent_pattern(sent)
            idx += 1
            sub_sent, org_value, idx = process_sentence_group(sentences, idx, org_value, sub_sent, main_p)
            add_sentence(sub_sent, org_value, tmp, tmp_value)
        else:
            add_sentence(sent, org_value, tmp, tmp_value)
            idx += 1

    sentences_labels = [[x, {'人工打分': 1, 'org_value_end': y}] for x, y in zip(tmp, tmp_value)]
    sent_str = "".join([f"句子{idx}：{x[0].strip()}\n" for idx, x in enumerate(sentences_labels)])
    return sentences_labels
