export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
MODEL_DIR_PATH=""
TASK_LIST="gsm8k_nounreplace_semantic1 gsm8k_nounreplace_semantic2 gsm8k_nounreplace_semantic3"
MODEL_LIST="Qwen2.5-1.5B Qwen2.5-7B Qwen2.5-72B Meta-Llama-3.1-8B Meta-Llama-3.1-70B"

for task in $TASK_LIST; do
    for model in $MODEL_LIST; do
        lm_eval --model hf \
            --model_args "pretrained="$MODEL_DIR_PATH"/"$model"/",max_length=4096" \
            --include_path ./tasks \
            --tasks $task \
            --batch_size 8 \
            --device cuda:0 \
            --gen_kwargs do_sample=False \
            --output_path results/ \
            --log_samples 
    done
done