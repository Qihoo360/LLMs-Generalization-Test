# Setup
```shell
conda create -n lm_eval python=3.12 -y
conda activate lm_eval
pip install -e ../lm-evaluation-harness  # run from option_length/
```

# Praraphrase Datasets
```shell
python paraphrase/mmlu.py
python paraphrase/arc.py
```

# Download Datasets which is already praraphrased
Donwload datasets from Google Drive. [[google]](https://drive.google.com/file/d/15uxO5d8bJLFUV_1VFAsulH9H1DU9NySo/view?usp=sharing)
```shell
tar -xzvf datasets.tar.gz
```

# Evaluate MMLU Rewrite & ARC Rewrite
Evaluate models with MMLU and MMLU_rewrite:
- OpenAI gpt-4o-mini
- OpenAI gpt-4o
- meta-llama/Llama-3.1-8B
- meta-llama/Llama-3.1-70B
- Qwen/Qwen2.5-1.5B
- Qwen/Qwen2.5-7B
- Qwen/Qwen2.5-72B
```shell
export API360_KEY=YOUR_360_API_KEY
./scripts/eval_mmlu.sh
./scripts/eval_arc.sh
```

# Evaluate MMLU with vary length
Ablation study with meta-llama/Llama-3.1-8B
```shell
./scripts/eval_mmlu_vary.sh
```

# Evaluate Result
The final evaluation result is in the table below. The detailed results can be found in the `option_length/results/` directory.  
Origin refers to the original MMLU and ARC-C benchmarks. The corresponding lm-eval tasks are mmlu_generative & arc_challenge_mcq_generative.  
RL refers to lengthening the right option. The corresponding lm-eval tasks are mmlu_rewrite_long_generative & arc_challenge_rewrite_long_generative.  
WL refers to lengthening the wrong option. The corresponding lm-eval tasks are mmlu_rewrite_wrong1_generative & arc_challenge_rewrite_wrong1_generative.
| Benchmark | Model          | Origin | RL   | WL   |
|-----------|----------------|--------|------|------|
| **MMLU**  | Qwen2.5 1.5B   | 60.3   | 89.0 | 36.3 |
|           | Qwen2.5 7B     | 73.7   | 90.1 | 55.6 |
|           | Qwen2.5 72B    | 85.4   | 94.1 | 75.6 |
|           | LLaMa3.1 8B    | 65.5   | 85.6 | 53.6 |
|           | LLaMa3.1 70B   | 78.8   | 93.6 | 70.6 |
|           | GPT4o mini     | 76.5   | 87.2 | 70.6 |
|           | GPT4o          | 85.2   | 89.7 | 83.3 |
| **ARC-C** | Qwen2.5 1.5B   | 77.3   | 88.9 | 68.1 |
|           | Qwen2.5 7B     | 90.0   | 94.3 | 84.0 |
|           | Qwen2.5 72B    | 95.8   | 97.2 | 94.4 |
|           | LLaMa3.1 8B    | 78.1   | 85.2 | 74.7 |
|           | LLaMa3.1 70B   | 91.8   | 96.3 | 90.8 |
|           | GPT4o mini     | 91.8   | 95.1 | 91.4 |
|           | GPT4o          | 96.5   | 97.1 | 95.5 |


# Llama3.1-8 with MMLU vary length
| Settings | <10   | 10 to 20 | >20   |
|----------|-------|----------|-------|
| Origin   |       | *65.5%*   |       |
| RL       | 70.0% | 75.3%    | 84.0% |
| WL       | 64.5% | 60.7%    | 61.6% |
