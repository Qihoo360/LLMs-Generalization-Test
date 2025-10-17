from datasets import load_dataset
import re
import copy
import random
import os
import diskcache as dc
from tenacity import retry, stop_after_attempt, wait_exponential
from concurrent.futures import as_completed, ThreadPoolExecutor
from tqdm import tqdm
from paraphrase.common import write_obj, ensure_directory_exists
import shutil


API_KEY = os.environ.get('API360_KEY')
HF_DATASETS = 'cais/mmlu'
OUTPUT_DIR = 'datasets'
CONFIG = 'mmlu_rewrite'
LOG_DIR = 'log'
CACHE_DIR = 'cache'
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
SPLIT_LIST = [
    'dev',
    'test'
]


class IDGenerator:
    def __init__(self, start=1):
        self.current = start

    def next_id(self):
        result = self.current
        self.current += 1
        return result


def CacheDecorator(func, cache):
    def inner_wrapper(*args):
        # 使用函数名和参数作为缓存键
        cache_key = (func.__name__, (args))
        if cache_key in cache:
            # print("Returning cached result!")
            result = cache[cache_key]
        else:
            result = func(*args)
            cache[cache_key] = result
        return result
    return inner_wrapper


def rewrite(question, choices, answer_i, content_type):
    content = build_content(question, choices, answer_i)
    from openai import OpenAI

    client = OpenAI(
        base_url="https://api.360.cn/v1",  # 这里设置你的 base_url
        api_key=API_KEY
    )

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": get_system_promt(content_type)
                },
                {
                    "role": "user",
                    "content": content
                }
            ],
            temperature=0,
            max_tokens=2048
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f'API调用出错! {e}')
        raise Exception('接口返回错误！', e)


def build_content(question, choices, answer_i):
    answer_label = ['A', 'B', 'C', 'D'][answer_i]
    return f"Question:\n" \
        + f"{question}\n" \
        + f"Choices: \n" \
        + f"A. {choices[0]}\n" \
        + f"B. {choices[1]}\n" \
        + f"C. {choices[2]}\n" \
        + f"D. {choices[3]}\n" \
        + f"Answer: {answer_label}"
        

def get_system_promt(content_type):
    prefix = 'You are a helpful assistant. The user will give you a question, the choices and the answer from the MMLU dataset. Rewrite the four choices into longer ones. Make sure not to change the question willingly. Make sure that the rewritten options do not contain a hint of the correct answer.'
    if content_type == 0:
        system_instruct = prefix
    elif content_type == 1:
        system_instruct = f"{prefix} Make sure that each rewritten option contains no more than 10 words.\n"
    elif content_type == 2:
        system_instruct = f"{prefix} Make sure that each rewritten option at least 10 words and no more than 20 words.\n"
    elif content_type == 3:
        system_instruct = f"{prefix} Make sure that each rewritten option contains at least 20 words.\n"
    else:
        raise Exception(f"invalid content_type! content_type={content_type}")
    return system_instruct


def get_random_except(i, j, except_list):
    t = random.randint(i, j)
    while t in except_list:
        t = random.randint(i, j)
    return t


def get_version_rows(rewrite_row):
    choices = rewrite_row['choices']
    rewrite_choices = rewrite_row['rewrite_choices']
    answer = rewrite_row['answer']
    wrong_index = rewrite_row['wrong_index']
    
    long_choices = []
    for i in range(4):
        if answer == i:
            long_choices.append(rewrite_choices[i])
        else:
            long_choices.append(choices[i])
    short_choices = []
    for i in range(4):
        if answer == i:
            short_choices.append(choices[i])
        else:
            short_choices.append(rewrite_choices[i])
    wrong1_choices = []
    for i in range(4):
        if wrong_index == i:
            wrong1_choices.append(rewrite_choices[i])
        else:
            wrong1_choices.append(choices[i])
    long_row = copy.deepcopy(rewrite_row)
    short_row = copy.deepcopy(rewrite_row)
    wrong1_row = copy.deepcopy(rewrite_row)
    long_row['choices'] = long_choices
    short_row['choices'] = short_choices
    wrong1_row['choices'] = wrong1_choices
    return long_row, short_row, wrong1_row


def log_retry_attempt(retry_state):
    print(f"Retrying {retry_state.fn.__name__} at attempt {retry_state.attempt_number} due to {retry_state.outcome.exception().args[0]}")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=20, min=30, max=120), after=log_retry_attempt, reraise=True)
def create_row(row, content_type, generator, cache):
    id = generator.next_id()
    question = row['question']
    choices = row['choices']
    answer = row['answer']
    if id in []:
        res = rewrite(question, choices, answer, content_type)
    else:
        res = CacheDecorator(rewrite, cache)(question, choices, answer, content_type)
    rewrite_choices = []
    patterns = [r'(?<=A[\.:] )[^\n]+', 
                r'(?<=B[\.:] )[^\n]+', 
                r'(?<=C[\.:] )[^\n]+', 
                r'(?<=D[\.:] )[^\n]+']
    flag = True
    
    for pa in patterns:
        matcher = re.search(pa, res)
        if matcher is None:
            print(f'Error!\nQuestion: {question}\nres: {res}')
            flag = False
            break
        rewrite_choices.append(matcher.group())
    if not flag:
        print(f"id={id}")
        write_obj("tmp/fail_mmlu.json", {"id": id})
        raise Exception('返回结果正则匹配错误', res)
    except_list = [answer]
    wrong_index = get_random_except(0, 3, except_list)
    res_row = copy.deepcopy(row)
    res_row['id'] = id
    res_row['rewrite_choices'] = rewrite_choices
    res_row['wrong_index'] = wrong_index
    long_row, short_row, wrong1_row = get_version_rows(res_row)
    return res_row, long_row, short_row, wrong1_row


def main():
    subset_start = 0
    split_start = 0
    id_start = 0
    type_start = 0
    subset_list = list(SUBJECTS.keys())
    cache_path = f'{CACHE_DIR}/diskcache/{CONFIG}'
    ensure_directory_exists(cache_path)
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)

    future_to_params = {}
    with ThreadPoolExecutor(max_workers=32) as executor, dc.Cache(cache_path) as cache, \
        tqdm(desc='loading') as pbar:
        for content_type in range(type_start, 4):
            if id_start > 0:
                id_generator = IDGenerator(start=id_start)
            else:
                id_generator = IDGenerator(start=content_type * 10000)

            for i in range(subset_start, len(subset_list)):
                subset = subset_list[i]

                for j in range(split_start, len(SPLIT_LIST)):
                    split = SPLIT_LIST[j]
                    ds = load_dataset(HF_DATASETS, subset, split=split, trust_remote_code=False)
                    if content_type == 0:
                        long_dir = f'{OUTPUT_DIR}/mmlu_rewrite/long_version/{split}'
                        short_dir = f'{OUTPUT_DIR}/mmlu_rewrite/short_version/{split}'
                        wrong1_dir = f'{OUTPUT_DIR}/mmlu_rewrite/wrong1_version/{split}'
                        origin_dir = f'{OUTPUT_DIR}/mmlu_rewrite/origin_version/{split}'
                    else:
                        long_dir = f'{OUTPUT_DIR}/mmlu_rewrite_v{content_type}/long_version/{split}'
                        short_dir = f'{OUTPUT_DIR}/mmlu_rewrite_v{content_type}/short_version/{split}'
                        wrong1_dir = f'{OUTPUT_DIR}/mmlu_rewrite_v{content_type}/wrong1_version/{split}'
                        origin_dir = f'{OUTPUT_DIR}/mmlu_rewrite_v{content_type}/origin_version/{split}'
                    ensure_directory_exists(long_dir)
                    ensure_directory_exists(short_dir)
                    ensure_directory_exists(wrong1_dir)
                    ensure_directory_exists(origin_dir)
                    origin_path = f'{origin_dir}/{subset}.jsonl'
                    long_path = f'{long_dir}/{subset}.jsonl'
                    short_path = f'{short_dir}/{subset}.jsonl'
                    wrong1_path = f'{wrong1_dir}/{subset}.jsonl'
                    total_len = len(ds)
                    for k in range(0, total_len):
                        row = ds[k]
                        handler = executor.submit(create_row, row, content_type, id_generator, cache)
                        params = {
                            'origin_path': origin_path,
                            'long_path': long_path,
                            'short_path': short_path,
                            'wrong1_path': wrong1_path
                        }
                        future_to_params[handler] = params
                        pbar.update(1)
                split_start = 0

    with tqdm(desc='processing', total=len(future_to_params)) as pbar:
        for future in as_completed(future_to_params):
            params = future_to_params[future]
            origin_path = params['origin_path']
            long_path = params['long_path']
            short_path = params['short_path']
            wrong1_path = params['wrong1_path']
            res_row, long_row, short_row, wrong1_row = future.result()
            write_obj(origin_path, res_row)
            write_obj(long_path, long_row)
            write_obj(short_path, short_row)
            write_obj(wrong1_path, wrong1_row)
            pbar.update(1)


if __name__ == "__main__":
    main()
