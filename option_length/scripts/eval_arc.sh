#! /bin/bash

task_list=("arc_challenge_mcq_generative" "arc_challenge_rewrite_long_generative" "arc_challenge_rewrite_short_generative" "arc_challenge_rewrite_wrong1_generative")

model_name_list=("Llama-3.1-8B" \
"Qwen2.5-1.5B" \
"Qwen2.5-7B")
model_path_list=("meta-llama/Llama-3.1-8B" \
"Qwen/Qwen2.5-1.5B" \
"Qwen/Qwen2.5-7B")

model_num=${#model_name_list[@]}
for ((i=0; i<$model_num; i++)); do
    model_name=${model_name_list[$i]}
    model_path=${model_path_list[$i]}

    log_dir=./run_log/$model_name
    mkdir -p $log_dir
    for task_name in "${task_list[@]}"; do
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


model_name_list=("Llama-3.1-70B" \
"Qwen2.5-72B")
model_path_list=("meta-llama/Llama-3.1-70B" \
"Qwen/Qwen2.5-72B")

model_num=${#model_name_list[@]}
for ((i=0; i<$model_num; i++)); do
    model_name=${model_name_list[$i]}
    model_path=${model_path_list[$i]}

    log_dir=./run_log/$model_name
    mkdir -p $log_dir
    for task_name in "${task_list[@]}"; do
        current_date_time=$(date +"%Y%m%d_%H%M%S")
        log_file=$log_dir/${task_name}_${current_date_time}.log
        scripts/run_big.sh \
        --model_name ${model_name} \
        --model_path ${model_path} \
        --task_name ${task_name} \
        --config_name 5-shot \
        --batch_size 16 \
        --num_fewshot 5 \
        --gen_kwargs max_new_tokens=5 \
        >> ${log_file} 2>&1
    done
done

model_name_list=("gpt-4o" \
"gpt-4o-mini")

model_num=${#model_name_list[@]}
for ((i=0; i<$model_num; i++)); do
    model_name=${model_name_list[$i]}

    log_dir=./run_log/$model_name
    mkdir -p $log_dir
    for task_name in "${task_list[@]}"; do
        current_date_time=$(date +"%Y%m%d_%H%M%S")
        log_file=$log_dir/${task_name}_${current_date_time}.log
        scripts/run.sh \
        --model_type 360-chat-completions \
        --model_name ${model_name} \
        --model_args num_concurrent=1,max_retries=3,content_filter=False,user=andy,tokenizer=cl100k_base,temperature=0,max_tokens=2048 \
        --config_name 5_shot \
        --task_name ${task_name} \
        --num_fewshot 5 \
        --batch_size 1 \
        >> ${log_file} 2>&1
    done
done
