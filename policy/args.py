# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

import sys
import os
from gpatch.training.arguments import gpatch_extra_args

def get_tasks_args(parser):
    parser = gpatch_extra_args(parser)

    group = parser.add_argument_group(title='dqa-ppo-actor')
    group.add_argument('--rm-1-sentence', action='store_true')
    group.add_argument('--is-think-end',
                       action='store_true',
                       help='''判断input是否采样强制解码模式''')
    group.add_argument('--system-prompt-format',
                       type=str,
                       default=None,
                       choices=['without_prompt'],
                       help='''用于拼接system prompt 的格式。''')
    # not in use for this task
    group.add_argument('--use-difficulty-aware', action='store_true', help="是否使用样本难度权重")
    group.add_argument('--use-sample-balance', action='store_true', help="是否使用正负样本均衡缩放策略")
    group.add_argument('--use-entropy-adv', action='store_true', help="是否使用熵基优势函数")
    group.add_argument('--rm_wf', type=str, default=None, help='sents_rm_output_path')
    group.add_argument('--sents_rm_wf', type=str, default=None, help='sents_rm_output_path')
    group.add_argument('--rm-mo-rm-type',
                       type=str,
                       default='default',
                       choices=['default', 'qa_pair', 'qa_dt', 'da_sent', 'qa_pair_mo', 'a_dt_fg'],
                       help='the type of mo-rm-sentence')
    group.add_argument('--rm-sentence-return-attribute',
                       action='store_true',
                       help='rm sentence return attribute directly')
    group.add_argument('--ppo-sampling-keeping-strategy',
                       type=str,
                       default='best-and-worst',
                       choices=['best-and-worst', 'test', 'all', 'pods'],
                       help='''
ppo 多重采样保留策略。需要自己确保能 match `--ppo-sampling-keep` 。
                       ''')
    # anchor
    group.add_argument("--grpo-anchor-num", type=int, default=0,
                       help="the num of grpo anchors")
    group.add_argument("--grpo-anchor-gamma", type=float, default=0.5,
                       help="the gamma of grpo anchor sample")
    # no thinking before answer, since we already have sentence-level thinking 
    group.add_argument("--answer-types", type=str, default='no_thinking', choices=['box', 'no_box', 'no_thinking'],
                       help="the answer types")
    group.add_argument(
        "--selected-way",
        type=str,
        default='max_value',
        choices=[
            'random',
            'min_lens',
            'max_lens',
            'max_value',
        ],
    )
    # stop token
    group.add_argument('--reward-model-stop-token',
                       type=str,
                       default=None,
                       help="the stop token of rm model")
    return parser