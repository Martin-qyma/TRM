# 1. Convert Megatron checkpoint to Huggingface checkpoint
export MASTER_ADDR="127.0.0.1"
export MASTER_PORT=65534
readonly OUT_HF_CKPT="" # output huggingface checkpoint path
readonly HF_HUB_DIR="" # DeepSeek-R1-Distill-Qwen-32B huggingface path
readonly MLM_CKPT="" # input megatron checkpoint path

ARGS="
    --model_arch dsr1-distill-qwen2.5-32b \
    --convert_way mlm_to_hf \
    --megatron_load_dir $MLM_CKPT \
    --megatron_save_dir xxx \
    --hf_load_dir xxx \
    --hf_save_dir $OUT_HF_CKPT \
    --hf_py_source_file $HF_HUB_DIR \
    --tokenizer_path $HF_HUB_DIR \
    --hf_config_json $HF_HUB_DIR/config.json \
    --bf16 \
    --dist_ckpt_format torch_dist \
"

# Download https://github.com/Tencent/Wechat-YATT and set the path here.
readonly GCORE_PATH=""
readonly RUN_PY="${GCORE_PATH}/tools/px_ckpt_conv/px_ckpt_conv.py"
PYTHONPATH="${PYTHONPATH}:${MCORE}:${GCORE}" python $RUN_PY $ARGS

# 2. Infer from saved huggingface checkpoint
python evaluate/infer.py --input --output --checkpoint

# 3. Evaluate the inferred result
# 3.1 prepare for feed into gpt
python evaluate/preprocess.py --input --output --type --anchor
# 3.2 postprocess completion to get evaluation result
python evaluate/postprocess.py --input --type