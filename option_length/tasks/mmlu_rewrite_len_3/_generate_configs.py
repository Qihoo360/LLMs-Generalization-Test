"""
Take in a YAML, and output all "other" splits with this YAML
"""

import argparse
import logging
import os

import ruamel.yaml
from tqdm import tqdm


eval_logger = logging.getLogger("lm-eval")


SUBJECTS = {
    "abstract_algebra": "stem",
    "anatomy": "stem",
    "astronomy": "stem",
    "business_ethics": "other",
    "clinical_knowledge": "other",
    "college_biology": "stem",
    "college_chemistry": "stem",
    "college_computer_science": "stem",
    "college_mathematics": "stem",
    "college_medicine": "other",
    "college_physics": "stem",
    "computer_security": "stem",
    "conceptual_physics": "stem",
    "econometrics": "social_sciences",
    "electrical_engineering": "stem",
    "elementary_mathematics": "stem",
    "formal_logic": "humanities",
    "global_facts": "other",
    "high_school_biology": "stem",
    "high_school_chemistry": "stem",
    "high_school_computer_science": "stem",
    "high_school_european_history": "humanities",
    "high_school_geography": "social_sciences",
    "high_school_government_and_politics": "social_sciences",
    "high_school_macroeconomics": "social_sciences",
    "high_school_mathematics": "stem",
    "high_school_microeconomics": "social_sciences",
    "high_school_physics": "stem",
    "high_school_psychology": "social_sciences",
    "high_school_statistics": "stem",
    "high_school_us_history": "humanities",
    "high_school_world_history": "humanities",
    "human_aging": "other",
    "human_sexuality": "social_sciences",
    "international_law": "humanities",
    "jurisprudence": "humanities",
    "logical_fallacies": "humanities",
    "machine_learning": "stem",
    "management": "other",
    "marketing": "other",
    "medical_genetics": "other",
    "miscellaneous": "other",
    "moral_disputes": "humanities",
    "moral_scenarios": "humanities",
    "nutrition": "other",
    "philosophy": "humanities",
    "prehistory": "humanities",
    "professional_accounting": "other",
    "professional_law": "humanities",
    "professional_medicine": "other",
    "professional_psychology": "social_sciences",
    "public_relations": "social_sciences",
    "security_studies": "social_sciences",
    "sociology": "social_sciences",
    "us_foreign_policy": "social_sciences",
    "virology": "other",
    "world_religions": "humanities",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_yaml_path", required=True)
    parser.add_argument("--save_prefix_path", default="mmlu")
    parser.add_argument("--cot_prompt_path", default=None)
    parser.add_argument("--task_prefix", default="")
    parser.add_argument("--group_prefix", default="")
    parser.add_argument("--type", default="")
    parser.add_argument("--aggregate_metric", default="")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # get filename of base_yaml so we can `"include": ` it in our "other" YAMLs.
    base_yaml_name = os.path.split(args.base_yaml_path)[-1]
    # with open(args.base_yaml_path, encoding="utf-8") as f:
    #     base_yaml = yaml.full_load(f)

    if args.cot_prompt_path is not None:
        import json

        with open(args.cot_prompt_path, encoding="utf-8") as f:
            cot_file = json.load(f)

    ALL_CATEGORIES = {}
    for subject, category in tqdm(SUBJECTS.items()):
        ALL_CATEGORIES.setdefault(category, [])
        ALL_CATEGORIES[category].append(subject)

        if args.cot_prompt_path is not None:
            description = cot_file[subject]
        else:
            description = f"The following are multiple choice questions (with answers) about {subject}.\n"
            # print(description)

        yaml_dict = {
            "include": base_yaml_name,
            "tag": f"mmlu_rewrite_v3_{args.task_prefix}_{category}"
            if args.task_prefix != ""
            else f"mmlu_{category}",
            "task": f"mmlu_rewrite_v3_{args.task_prefix}_{subject}"
            if args.task_prefix != ""
            else f"mmlu_rewrite_v3_{subject}",
            "task_alias": subject.replace("_", " "),
            "dataset_name": f'{subject}_{args.type}',
            "description": description,
        }

        file_save_path = args.save_prefix_path + f"_{subject}.yaml"
        eval_logger.info(f"Saving yaml for subset {subject} to {file_save_path}")
        with open(file_save_path, "w", encoding="utf-8") as yaml_file:
            yaml = ruamel.yaml.YAML()
            yaml.dump(
                yaml_dict,
                yaml_file,
            )

    mmlu_subcategories = {}
    for category in ALL_CATEGORIES.keys():
        subsets = ALL_CATEGORIES[category]
        if args.task_prefix != "":
            mmlu_subcategories[category] = [
                f"mmlu_rewrite_v3_{args.task_prefix}_{s}" for s in subsets
            ]
        else:
            mmlu_subcategories[category] = [
                f"mmlu_rewrite_v3_{s}" for s in subsets
            ]

    if args.group_prefix != "":
        file_save_path = args.group_prefix + ".yaml"
    else:
        file_save_path = args.save_prefix_path + ".yaml"

    group_tasks = []
    for category in ALL_CATEGORIES.keys():
        group_tasks.append({"group": category, 
                            "task": [f"mmlu_rewrite_v3_{args.task_prefix}_{category}"], 
                            "aggregate_metric_list": [{
                                "metric": args.aggregate_metric,
                                "aggregation": "mean",
                                "weight_by_size": True,
                                "filter_list": "flexible-extract"
                                }]})
    

    eval_logger.info(f"Saving benchmark config to {file_save_path}")
    task_prefix = 'mmlu'
    if len(args.task_prefix) > 0:
        task_prefix = args.task_prefix
    with open(file_save_path, "w", encoding="utf-8") as yaml_file:
        yaml = ruamel.yaml.YAML()
        yaml.indent(mapping=2, sequence=4, offset=2)
        yaml.dump(
            {
                "group": f"mmlu_rewrite_v3_{task_prefix}",
                "tag": f"mmlu_rewrite_v3 ({args.type} answer, generative)",
                "task": group_tasks,
                "aggregate_metric_list": [{
                    "metric": args.aggregate_metric,
                    "aggregation": "mean",
                    "weight_by_size": True,
                    "filter_list": "flexible-extract"
                    }],
                "metadata": {"version": 2.0}
            },
            yaml_file
        )
