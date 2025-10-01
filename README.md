# From Faithfulness to Correctness: Generative Reward Models that Think Critically

[[📜 Paper](https://arxiv.org/abs/2509.25409)] [[🖥️ Code](https://github.com/Martin-qyma/TRM)] [[🤗 Hugging Face](https://huggingface.co/QiyaoMa/TRM)]

In this repository, we introduce the **Thinking-supervised Reward Model (TRM)**: a sentence-level generative reward model that equips language models with *critical thinking* abilities. TRM enables stepwise reasoning—from document faithfulness to factual correctness—for Chinese question answering (QA) tasks with supporting documents.

## Thinking-supervised Reward Model (TRM)
Given a query, answer, and supporting documents, TRM first assesses the faithfulness of each answer sentence to the supporting documents, and then applies a reasoning step to evaluate sentence-level correctness.
<img src='Reward Model.png' />

## Policy Optimization
TRM is further incorporated into policy optimization within a reinforcement learning (RL) framework, where TRM ensures correctness and an auxiliary reward model addresses usefulness.
<img src='Policy Model.png' />

## Getting Started
Please follow the steps below to set up, train, and evaluate with the Thinking-supervised Reward Model (TRM).

### 1. Clone the dependency repository
Our work is developed using [Wechat-YATT](https://github.com/Tencent/Wechat-YATT.git). Please clone it into a subdirectory of this repository:
```
git clone https://github.com/Tencent/Wechat-YATT.git
```

### 2. Download the TRM checkpoint
Download the pre-trained TRM from Hugging Face: [https://huggingface.co/QiyaoMa/TRM](https://huggingface.co/QiyaoMa/TRM).

### 3. Prepare scripts and configuration
Follow instructions in the following scripts to provide dataset/model paths, cluster settings, and any required environment variables:
- `preprocess/preprocess.sh`
- `policy/grpo.sh`
- `train.sh`
- `evaluate.sh`

### 4. Train with TRM
To train your policy model with the provided TRM checkpoint, run `sh train.sh`:
- Input: query, supporting documents
- Output: updated policy model

### 5. Evaluate correctness and usefulness
To evaluate both correctness and usefulness of the policy model, run `sh evaluate.sh`:
1. Convert Megatron checkpoint to Huggingface checkpoint
2. Generate answers using the policy model
3. Evaluate with LLM-as-a-Judge

<!-- ## Citation
If you find this repository useful for your research, please consider citing our paper:
```

``` -->