# coding=utf-8
# copyright (c) 2025 tencent inc. all rights reserved.
# yunshengshi@tencent.com, oriontian@tencent.com, luckytyang@tencent.com
# qiyaoma@tencent.com

from typing import Dict, List, Union, Any, Optional

import torch

from megatron.training.global_vars import (
    get_args,
    get_timers,
)

from gpatch.training.v3.grpo_gen_rm import GrpoGenRmTrainerV3
from gpatch.core.parallel_state import (
    is_mp_head,
)


class GrpoMoGenRmTrainer(GrpoGenRmTrainerV3):

    def __init__(self):
        self.engine = None

    @torch.no_grad()
    def generate_rewards(self,
                         gen_rm_func,
                         batch: Optional[Dict[str, Union[int, List[Any]]]]):
        args = get_args()
        timers = get_timers()
        assert is_mp_head()
        rollout_batch = gen_rm_func(self.engine, batch)
        return rollout_batch
