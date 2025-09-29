# From Faithfulness to Correctness: Generative Reward Models that Think Critically
In this repo, we present **Thinking-supervised Reward Model (TRM)**, a sentence-level generative reward model designed to equip language models with enhanced *critical thinking* abilities for Chinese question answering (QA) tasks with supporting documents.

## Thinking-supervised Reward Model (TRM)
Given a query, answer, and supporting documents, TRM first assesses the faithfulness of each answer sentence to the supporting documents, and then applies a reasoning step to evaluate sentence-level correctness.
<img src='Reward Model.png' />

## Policy Optimization
TRM is further incorporated into policy optimization within a reinforcement learning (RL) framework, where TRM ensures correctness and an auxiliary reward model addresses usefulness.
<img src='Policy Model.png' />

## Getting Started
Our work is developed using [Wechat-YATT](https://github.com/Tencent/Wechat-YATT.git). To get started, first clone the repository:
```
git clone https://github.com/Tencent/Wechat-YATT.git
```
To train your policy model with the provided **Thinking-supervised Reward Model (TRM)**, run `sh train.sh`:
- Input: query, supporting documents
- Output: updated policy model

To evaluate both correctness and usefulness of the policy model, run `sh evaluate.sh`:
1. Convert Megatron checkpoint to Huggingface checkpoint
2. Generate answers using the policy model
3. Evaluate with LLM-as-a-Judge

Please follow the instructions in `preprocess/preprocess.sh`, `policy/grpo.sh`, `train.sh` and `evaluate.sh` to provide the necessary information before running.