# Generalization Stress Test: Noun Replacement on GSM8K

This repository contains code and data for evaluating large language models' robustness to **irrelevant noun replacement** in the GSM8K dataset, as part of our "Generalization Stress Test" framework.

##  Directory Structure

```
sementic_nouns_replace/
├── datasets/
│   └── gsm8k_nounreplace_semantic1/
│       └── main/
│           └── test-00000-of-00001.parquet
│   └── gsm8k_nounreplace_semantic2/
│       └── main/
│           └── test-00000-of-00001.parquet
│   └── gsm8k_nounreplace_semantic3/
│       └── main/
│           └── test-00000-of-00001.parquet
evalute/
└── run.sh  # Evaluation script
preprocess_data/
└── generate_gsm8k_sementic_data.py  # generate data script, no need to regenerate
```

##  Preprocessed Datasets

We provide three versions of the GSM8K dataset with irrelevant nouns replaced at varying levels of semantic similarity:

- `gsm8k_nounreplace_semantic1`: Nouns replaced with **semantically similar** terms (e.g., *John → Mike*).
- `gsm8k_nounreplace_semantic2`: Replaced with **semantically different but realistic** terms (e.g., *John → Elephant*).
- `gsm8k_nounreplace_semantic3`: Replaced with **highly imaginative/fantastical** terms (e.g., *John → Alien gemstone*).

All data is stored in `.parquet` format and already pre-generated — no need to regenerate.

---

##  How to Evaluate

To run evaluation on all three semantic replacement datasets, use:

```bash
bash evalute/run.sh
```


---

##  Tested Models

The noun replacement experiments have been benchmarked on the following LLMs:

- Qwen2.5 1.5B / 7B / 72B
- LLaMA3.1 8B / 70B
- GPT-4o mini
- GPT-4o


---
