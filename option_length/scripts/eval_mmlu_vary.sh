#! /bin/bash

length_list=("1" "2" "3")
format_list=("long_generative" "short_generative" "wrong1_generative")

model_name_list=("Llama-3.1-8B")
model_path_list=("meta-llama/Llama-3.1-8B")

model_num=${#model_name_list[@]}
for ((i=0; i<$model_num; i++)); do
    model_name=${model_name_list[$i]}
    model_path=${model_path_list[$i]}

    log_dir=./run_log/$model_name
    mkdir -p $log_dir
    # mmlu rewrite with vary length
    for length in "${length_list[@]}"; do
        for format in "${format_list[@]}"; do
            task_name="mmlu_rewrite_v${length}_${format}"
            current_date_time=$(date +"%Y%m%d_%H%M%S")
            log_file=$log_dir/${task_name}_${current_date_time}.log
            scripts/run.sh \
            --model_name ${model_name} \
            --model_path ${model_path} \
            --task_name ${task_name} \
            --config_name 5-shot \
            --batch_size 4 \
            --num_fewshot 5 \
            >> ${log_file} 2>&1
        done
    done
done
