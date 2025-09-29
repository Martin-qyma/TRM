# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# xiaotaoliu@tencent.com, nrwu@tencent.com
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

from dataclasses import dataclass
from gpatch.core.transformer.transformer_config import GpatchTransformerConfig

@dataclass
class RLConfig(GpatchTransformerConfig):
    grpo_anchor_num: int = 0
    ppo_sampling_keep: int = 1
    ppo_sampling_repeat: int = 1
    grpo_anchor_gamma: float = 0.5
    is_think_end: bool = False
    answer_types: str = "no_box"
    use_difficulty_aware: bool = False
    use_sample_balance: bool = False
    selected_way: str = "max_value"
    use_entropy_adv: bool = False
