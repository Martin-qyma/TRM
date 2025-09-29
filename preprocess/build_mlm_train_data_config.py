# Copyright (c) 2023 Tencent Inc. All Rights Reserved.
# Author: Shiyunsheng (yunshengshi@tencent.com)

# This file is used to build the config file for mlm training data.
import os
import sys
import json

data_path = sys.argv[1]
wf = sys.argv[2]

# sample text format
text = """
{
    "train_data_infos": {
        "dqa-rm-sentence": {
            "path": "",
            "probability": 1.0,
            "sample_rate": 1.0
        }
    },
    "eval_data_infos": {
        "dqa-rm-sentence": {
            "path": "",
            "probability": 1.0,
            "sample_rate": 1.0
        }
    }
}
"""
text = text.strip()
data = json.loads(text)
data['train_data_infos']['dqa-rm-sentence']['path'] = data_path
with open(wf, 'w', encoding='utf-8') as wf:
    wf.write(json.dumps(data, ensure_ascii=False) + '\n')