# copyright (c) 2024 tencent inc. all rights reserved.
# nrwu@tencent.com

# Download https://github.com/Tencent/Wechat-YATT and set the path here.
readonly G_PATH=""
readonly RUN_DATA_PROCESS_PY="${G_PATH}/megatron_datasets/preprocess_indexed_jsonl_dataset.py"
readonly RUN_BUILD_TRAIN_CONFIG_PY="preprocess/build_mlm_train_data_config.py"

data_path=$1

buildTrainData()
{
    head -n 1 /etc/mpi/hostfile > /root/hostfile
    mlm_data_path="${data_path}.mlm_data/qa_dt_data"
    mlm_data_config_path="${data_path}.mlm_data.config.json"
    if [ ! -f ${mlm_data_config_path} ]; then
        mkdir -p ${mlm_data_path}
        cp ${data_path} "${mlm_data_path}/part-1.jsonl"
        cd ${G_PATH}
        PYTHONPATH="${G_PATH}:${PYTHONPATH}" \
        mpirun -v --allow-run-as-root \
        --hostfile /root/hostfile \
        --oversubscribe -np 1 \
        -x PATH -x LIBRARY_PATH -x LD_LIBRARY_PATH \
        python3 ${RUN_DATA_PROCESS_PY} \
        --data_folder ${mlm_data_path} \
        --data_file_postfix 'jsonl' \
        --domain_name 'dqa-rm'

        cd ..
        python ${RUN_BUILD_TRAIN_CONFIG_PY} ${mlm_data_path} ${mlm_data_config_path} 
    fi
}

buildTrainData
