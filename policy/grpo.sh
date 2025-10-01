pip install mdit-py-plugins
pip install markdown-it-py
pip install jieba

readonly MPI_RANK="${OMPI_COMM_WORLD_RANK:-0}"
readonly MPI_SIZE="${OMPI_COMM_WORLD_SIZE:-1}"

# Download https://github.com/Tencent/Wechat-YATT and set the path here.
readonly GCORE_PATH=""
export PYTHONPATH="$PWD:$GCORE_PATH:$PYTHONPATH"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_SOCKET_IFNAME="bond1"
export GLOO_SOCKET_IFNAME="bond1"
export HF_DATASETS_OFFLINE=1
export NVTE_FUSED_ATTN=0
export NCCL_DEBUG=WARN
export RAY_DEDUP_LOGS=0
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=180000

# Special macro for Gaudi; it's fine to enable on GPU as well.
export HCCL_OVER_OFI=1
export HCCL_GAUDI_DIRECT=0
export PT_HPU_WAITSTREAM_AND_COLLECTIVE_USE_SAME_THREAD=1
export MLM_HPU_MAIN_GRAD_FLATTEN=1
DEVICE_TYPE='cuda'
readonly DIST_TIMEOUT_MIN=120000
export SCAL_TIMEOUT_VALUE_SECONDS=$((DIST_TIMEOUT_MIN*60))

readonly NODE_RANK="${OMPI_COMM_WORLD_RANK:-0}"
readonly NNODES="${OMPI_COMM_WORLD_SIZE:-1}"
readonly GPUS_PER_NODE=${GPUS_PER_NODE:-8}
readonly WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

readonly TOPO_CONFIG_FOLDER=$1
readonly PPO_ROLE=$2

SAMPLER_NNODES=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn sampler-nnodes`
SAMPLER_MASTER_ADDR=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn sampler-master-addr`
SAMPLER_SVR_IPS=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn sampler-svr-ips`
SAMPLER_SVR_PORTS=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn sampler-svr-ports`
SAMPLER_DIST_INIT_ADDRS=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn sampler-dist-init-addrs`
SAMPLER_TP_SIZE=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn sampler-tp-size`
SAMPLER_PP_SIZE=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn sampler-pp-size`

GEN_RM_NNODES=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn gen-rm-nnodes`
GEN_RM_MASTER_ADDR=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn gen-rm-master-addr`
GEN_RM_SVR_IPS=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn gen-rm-svr-ips`
GEN_RM_SVR_PORTS=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn gen-rm-svr-ports`
GEN_RM_DIST_INIT_ADDRS=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn gen-rm-dist-init-addrs`
GEN_RM_TP_SIZE=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn gen-rm-tp-size`
GEN_RM_PP_SIZE=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn gen-rm-pp-size`

ACTOR_NNODES=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn actor-nnodes`
ACTOR_MASTER_ADDR=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn actor-master-addr`
ACTOR_SVR_IPS=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn actor-svr-ips`
ACTOR_SVR_PORTS=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn actor-svr-ports`
ACTOR_NODE_IPS=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn actor-node-ips`
ACTOR_TP_SIZE=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn actor-tp-size`
ACTOR_PP_SIZE=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn actor-pp-size`
ACTOR_CP_SIZE=`python ${GCORE_PATH}/tools/auto_place.py --fn get --config-folder $TOPO_CONFIG_FOLDER --get-fn actor-cp-size`

if [ "$PPO_ROLE" = "actor" ]; then
  export MASTER_ADDR="${ACTOR_MASTER_ADDR:-localhost}"
  readonly MASTER_PORT=65523
elif [ "$PPO_ROLE" = "gen-rm" ]; then
  export MASTER_ADDR="${GEN_RM_MASTER_ADDR:-localhost}"
  readonly MASTER_PORT=65527
elif [ "$PPO_ROLE" = "sampler" ]; then
  export MASTER_ADDR="${SAMPLER_MASTER_ADDR:-localhost}"
  readonly MASTER_PORT=65531
else
  echo "$PPO_ROLE no support"
  exit 0
fi

# Fill in your own wandb api and url
export WANDB_API_KEY=
export WANDB_BASE_URL=
readonly USERNAME="policy_optimization"
# Qwen2.5-32B-Instruct Huggingface checkpoint
readonly ACTOR_TOKENIZER_MODEL=""
# DeepSeek-R1-Distill-Qwen-32B Huggingface checkpoint
readonly RM_TOKENIZER_MODELS=""
# Training dataset
RAW_DATA_PATH=""
sh preprocess/preprocess.sh ${RAW_DATA_PATH}
readonly DATA_PATH="${RAW_DATA_PATH}.mlm_data.config.json"
readonly MODEL_YAML="${GCORE_PATH}/gpatch/model_yamls/qwen2.5-32b-instruct.yaml"

# Input Megatron checkpoint
ACTOR_LOAD=""
# Megatron save path
ACTOR_SAVE=""

# Reward Models (DO NOT CHANGE ORDER UNLESS YOU FULLY UNDERSTAND THE LOADING PATTERN)
RM_LOAD=()
# Input RM checkpoint (DeepSeek-R1-Distill-Qwen-32B)
RM_LOAD+=("")
# TRM checkpoint (download from https://huggingface.co/QiyaoMa/TRM)
RM_LOAD+=("")
RM_LOAD="${RM_LOAD[*]}"

if [ "$PPO_ROLE" = "actor" ]; then
  readonly REF_LOAD_CHECKPOINT_DIR=${ACTOR_LOAD}
  readonly LOAD_CHECKPOINT_DIR=${ACTOR_LOAD}
  readonly SAVE_CHECKPOINT_DIR=${ACTOR_SAVE}
  readonly TOKENIZER_MODEL=$ACTOR_TOKENIZER_MODEL
  readonly TB_DIR="tb/grpo-actor"
  readonly WANDB_DIR="wandb2/grpo-actor"
  readonly WANDB_NAME="actor"
  readonly LR=1e-7
elif [ "$PPO_ROLE" = "gen-rm" ]; then
  readonly REF_LOAD_CHECKPOINT_DIR=${RM_LOAD}
  readonly LOAD_CHECKPOINT_DIR="none"
  readonly SAVE_CHECKPOINT_DIR="none"
  readonly TOKENIZER_MODEL=$RM_TOKENIZER_MODELS
  readonly TB_DIR="tb/grpo-gen-rm"
  readonly WANDB_DIR="wandb2/grpo-gen-rm"
  readonly WANDB_NAME="gen_rm"
  readonly LR=1e-7
elif [ "$PPO_ROLE" = "sampler" ]; then
  readonly LOAD_CHECKPOINT_DIR=${ACTOR_TOKENIZER_MODEL}
  readonly REF_LOAD_CHECKPOINT_DIR=${LOAD_CHECKPOINT_DIR}
  readonly SAVE_CHECKPOINT_DIR="none"
  readonly TOKENIZER_MODEL=$ACTOR_TOKENIZER_MODEL
  readonly TB_DIR="tb/grpo-sampler"
  readonly WANDB_DIR="wandb2/grpo-sampler"
  readonly WANDB_NAME="sampler"
  readonly LR=1e-7
else
  echo "$PPO_ROLE no support"
  exit 0
fi

if [ "$PPO_ROLE" = "gen-rm" ]; then
  SAVE_INTERVAL=100000
elif [ "$PPO_ROLE" = "actor" ]; then
  SAVE_INTERVAL=5
elif [ "$PPO_ROLE" = "sampler" ]; then
  SAVE_INTERVAL=20
else
  echo "$PPO_ROLE no support"
  exit 0
fi

readonly GEN_RM_DP_SIZE=$(($GPUS_PER_NODE*$GEN_RM_NNODES/$GEN_RM_TP_SIZE/$GEN_RM_PP_SIZE))

readonly SAMPLER_DP_SIZE=$(($GPUS_PER_NODE*$SAMPLER_NNODES/$SAMPLER_TP_SIZE/$SAMPLER_PP_SIZE))
readonly SAMPLER_MP_SIZE=$(($SAMPLER_TP_SIZE*$SAMPLER_PP_SIZE))

readonly ACTOR_CP_SIZE=1
readonly ACTOR_DP_SIZE=$(($GPUS_PER_NODE*$ACTOR_NNODES/$ACTOR_TP_SIZE/$ACTOR_PP_SIZE/$ACTOR_CP_SIZE))

if [ "$PPO_ROLE" = "actor" ]; then
  readonly TP_SIZE=$ACTOR_TP_SIZE
  readonly PP_SIZE=$ACTOR_PP_SIZE
  readonly EP_SIZE=1
  readonly CP_SIZE=$ACTOR_CP_SIZE
  readonly DP_SIZE=$ACTOR_DP_SIZE
elif [ "$PPO_ROLE" = "gen-rm" ]; then
  readonly TP_SIZE=$GEN_RM_TP_SIZE
  readonly PP_SIZE=$GEN_RM_PP_SIZE
  readonly EP_SIZE=1
  readonly CP_SIZE=1
  readonly DP_SIZE=$GEN_RM_DP_SIZE
elif [ "$PPO_ROLE" = "sampler" ]; then
  readonly TP_SIZE=$SAMPLER_TP_SIZE
  readonly PP_SIZE=$SAMPLER_PP_SIZE
  readonly EP_SIZE=1
  readonly CP_SIZE=1
  readonly DP_SIZE=$SAMPLER_DP_SIZE
fi

readonly ROLLOUT_MICRO_BATCH_SIZE=1
readonly ROLLOUT_GLOBAL_BATCH_SIZE=128
readonly ROLLOUT_BATCHING_MAX_BATCH_SIZE=16
readonly MICRO_BATCH_SIZE=1
if [ "$PPO_ROLE" = "actor" ]; then
    readonly GLOBAL_BATCH_SIZE=128
else
    # Sampler and RM do not require training and do not have a real GBS. Set to dp size for convenient scaling.
    readonly GLOBAL_BATCH_SIZE=$DP_SIZE
fi

readonly PPO_LOGPS_FWD_MICRO_BATCH_SIZE=1
readonly TRAIN_ITERS=-1
readonly EVAL_ITERS=0
readonly SEQ_LENGTH=$((22*1024))
readonly RESP_SEQ_LENGTH=$((6*1024))
readonly MAX_SAMPLING_RETRIES=8

echo "INFO
MPI_RANK $MPI_RANK
PPO_ROLE $PPO_ROLE
NODE_RANK $NODE_RANK
NNODES $NNODES
TP_SIZE $TP_SIZE
PP_SIZE $PP_SIZE
EP_SIZE $EP_SIZE
CP_SIZE $CP_SIZE
DP_SIZE $DP_SIZE
MICRO_BATCH_SIZE $MICRO_BATCH_SIZE
GRADIENT_ACCUMULATE_STEP $GRADIENT_ACCUMULATE_STEP
GLOBAL_BATCH_SIZE $GLOBAL_BATCH_SIZE
SAMPLER_SVR_IPS $SAMPLER_SVR_IPS
SAMPLER_SVR_PORTS $SAMPLER_SVR_PORTS
"

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT \
"

MP_ARGS="
    --tensor-model-parallel-size $TP_SIZE \
    --pipeline-model-parallel-size $PP_SIZE \
    --sequence-parallel \
    --context-parallel-size $CP_SIZE \
    --use-distributed-optimizer \
"

if [ "$PPO_ROLE" = "sampler" ]; then
    MP_ARGS="$MP_ARGS
        --use-tp-pp-dp-mapping \
    "
fi

TRAINING_ARGS="
    --use-mcore-models \
    --seq-length $SEQ_LENGTH \
    --seed 1111 \
    --no-check-for-nan-in-loss-and-grad \
    --eod-mask-loss \
    --micro-batch-size $MICRO_BATCH_SIZE \
    --global-batch-size $GLOBAL_BATCH_SIZE \
    --train-iters $TRAIN_ITERS \
    --lr $LR \
    --min-lr 5e-9 \
    --lr-warmup-iters 20 \
    --lr-decay-style cosine \
    --optimizer adam \
    --weight-decay 0 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --adam-eps 1e-8 \
    --attention-backend flash \
    --use-flash-attn \
    --recompute-granularity full \
    --recompute-method uniform \
    --recompute-num-layers 1 \
"

if [ "$PPO_ROLE" = "actor" ] || [ "$PPO_ROLE" = "sampler" ]; then
  TRAINING_ARGS="$TRAINING_ARGS
      --untie-embeddings-and-output-weights \
  "
fi

DATA_ARGS="
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model ${TOKENIZER_MODEL} \
    --actor-tokenizer-model $ACTOR_TOKENIZER_MODEL \
    --rm-tokenizer-models \
      $RM_TOKENIZER_MODELS \
      $ACTOR_TOKENIZER_MODEL \
    --dataloader-type external \
    --vocab-file none \
    --merge-file none \
    --num-workers 1 \
    --px-data-config-path ${DATA_PATH} \
    --px-shuffle-data \
    --px-shuffle-buffer-size 100000 \
"

OUTPUT_ARGS="
    --ckpt-format torch_dist \
    --log-interval 1 \
    --save-interval -1 \
    --tensorboard-dir $TB_DIR \
    --tensorboard-log-interval 1 \
    --eval-interval 1 \
    --eval-iters $EVAL_ITERS \
    --no-save-optim \
    --no-save-rng \
    --wandb-project $USERNAME \
    --wandb-exp-name $WANDB_NAME \
    --wandb-save-dir $WANDB_DIR \
"


GEN_ARGS="
    --ppo-sort-prompts-across-batches 8 \
    --ppo-rollout-max-prompt-len-diff 128 \
"


RL_ARGS="$GEN_ARGS
    --ppo-auto-calc-args \
    --distributed-timeout-minutes $DIST_TIMEOUT_MIN \
    --ppo-display-rollout-generation \
    --ppo-disable-tqdm \
    --ppo-standalone-sampler \
    --use-gen-rm \
    --no-use-rm-and-critic \
    --infer-engine-impl sglang \
    --hf-config-json-path $TOKENIZER_MODEL/config.json \
    --ppo-actor-node-ips $ACTOR_NODE_IPS \
    --ppo-actor-data-parallel-size $ACTOR_DP_SIZE \
    --ppo-actor-pipeline-model-parallel-size $ACTOR_PP_SIZE \
    --ppo-gen-rm-ips $GEN_RM_SVR_IPS \
    --ppo-gen-rm-ports $GEN_RM_SVR_PORTS \
    --ppo-gen-rm-pipeline-model-parallel-size $GEN_RM_PP_SIZE \
    --ppo-gen-rm-tensor-model-parallel-size $GEN_RM_TP_SIZE \
    --ppo-gen-rm-data-parallel-size $GEN_RM_DP_SIZE \
    --gen-rm-dist-init-addrs $GEN_RM_DIST_INIT_ADDRS \
    --ppo-sampler-ips $SAMPLER_SVR_IPS \
    --ppo-sampler-ports $SAMPLER_SVR_PORTS \
    --sampler-dist-init-addrs $SAMPLER_DIST_INIT_ADDRS \
    --ppo-sampler-tensor-model-parallel-size $SAMPLER_TP_SIZE \
    --ppo-sampler-pipeline-model-parallel-size $SAMPLER_PP_SIZE \
    --ppo-sampler-data-parallel-size $SAMPLER_DP_SIZE \
    --ppo-step-update-sampler-interval 1 \
    --ppo-max-epochs 2 \
    --ppo-max-epochs-2 1 \
    --ppo-step-save-interval $SAVE_INTERVAL \
    --ppo-step-per-epoch -1 \
    --ppo-rollout-micro-batch-size $ROLLOUT_MICRO_BATCH_SIZE \
    --ppo-rollout-global-batch-size $ROLLOUT_GLOBAL_BATCH_SIZE \
    --ppo-resp-seq-len $RESP_SEQ_LENGTH \
    --ppo-rollout-pad-to-multiple-of 2048 \
    --ppo-logps-fwd-micro-batch-size $PPO_LOGPS_FWD_MICRO_BATCH_SIZE \
    --combine-rm-and-critic-server \
    --ppo-rollout-top-p 0.8 \
    --ppo-rollout-top-k 40 \
    --ppo-rollout-temperature 1.0 \
    --ppo-gen-rm-top-p 0.8 \
    --ppo-gen-rm-top-k 0 \
    --ppo-gen-rm-temperature 1.0 \
    --ppo-ratio-eps 0.2 \
    --ppo-reward-len-penalty-coef 0.0 \
    --ppo-reward-len-penalty-mean 300 \
    --ppo-reward-len-penalty-std 128 \
    --ppo-reward-clip-val 0.0 \
    --ppo-sampling-keeping-strategy all \
    --ppo-sampling-repeat 32 \
    --ppo-sampling-keep 32 \
    --ppo-use-absolute-kl \
    --use-grpo \
    --grpo-advantage-epsilon 1e-4 \
    --grpo-kl-loss-beta 1e-2 \
    --rm-head-arch single_layer \
    --ppo-save-first-rollout-data \
    --ppo-grpo-reward-type rm_with_rule \
    --gen-term-at-nan \
    --grpo-prefetch-samplings \
    --ppo-dynamic-sampling-max-replay $MAX_SAMPLING_RETRIES \
    --answer-types no_thinking \
    --sampler-gpu-memory-utilization 0.5 \
    --gen-rm-gpu-memory-utilization 0.5 \
    --ppo-num-rm 2 \
    --ppo-early-swap-model \
"

if [ "$PPO_ROLE" = "actor" ]; then
  RL_ARGS="$RL_ARGS
      --ppo-actor-freeze-ppo-steps 0 \
      --ppo-value-truncate-head \
      --system-prompt-format without_prompt \
      --grpo-anchor-num 0 \
      --grpo-anchor-gamma 0.000 \
      --rm-1-sentence \
  "
elif [ "$PPO_ROLE" = "gen-rm" ]; then
  RL_ARGS="$RL_ARGS
      --ppo-gen-rm-resp-seq-len 4096 \
  "
elif [ "$PPO_ROLE" = "sampler" ]; then
  RL_ARGS="$RL_ARGS
      --system-prompt-format without_prompt \
      --grpo-anchor-num 0 \
      --grpo-anchor-gamma 0.000 \
      --rm-1-sentence \
  "
fi

# Remove FINETUNE_ARGS when doing warm start
if [ "$PPO_ROLE" = "sampler" ]; then
  FINETUNE_ARGS="
      --finetune \
      --no-load-optim \
      --no-load-rng \
  "
else
  FINETUNE_ARGS="
      --finetune \
  "
fi


if [ "$PPO_ROLE" = "actor" ]; then
  RUN_PY="policy/train_ppo_mo_rm_actor.py"
elif [ "$PPO_ROLE" = "gen-rm" ]; then
  RUN_PY="policy/train_ppo_mo_gen_rm.py"
elif [ "$PPO_ROLE" = "sampler" ]; then
  RUN_PY="policy/train_ppo_mo_rm_sampler.py"
else
  echo "no ${PPO_ROLE}"
  exit 0
fi

torchrun $DISTRIBUTED_ARGS $RUN_PY \
    $MP_ARGS \
    $TRAINING_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    $RL_ARGS \
    $FINETUNE_ARGS \
    --cli-arg-yaml-cfgs $MODEL_YAML \
    --distributed-backend nccl \
    --save $SAVE_CHECKPOINT_DIR \
    --load $LOAD_CHECKPOINT_DIR \
    --load-ref $REF_LOAD_CHECKPOINT_DIR
