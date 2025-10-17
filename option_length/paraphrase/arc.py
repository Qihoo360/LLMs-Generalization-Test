from datasets import load_dataset
import requests
import json
import re
import copy
import random
import os
import diskcache as dc
from tenacity import retry, stop_after_attempt, wait_exponential
from concurrent.futures import as_completed, ThreadPoolExecutor
import os
import jsonlines
from tqdm import tqdm
import shutil
from option_length.paraphrase.common import write_obj, ensure_directory_exists


API_KEY = os.environ.get('API_KEY')
CONFIG = 'ai2_arc'
HF_DATASETS = 'data/hf/ai2_arc'
OUTPUT_DIR = f'data/rewrite/{CONFIG}'
LOG_DIR = 'log'
CACHE_DIR = 'cache'
SUBJECTS = {
    'ARC-Challenge': None,
    'ARC-Easy': None
}
SPLIT_LIST = [
    'validation',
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


def rewrite(question, choices, answer_i):
    content = build_content(question, choices, answer_i)
    from openai import OpenAI

    client = OpenAI(
        base_url="https://api.360.cn/v1",
        api_key=API_KEY
    )

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": get_system_promt()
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
    choice_text_list = choices['text']
    choice_label_list = choices['label']
    answer_label = choice_label_list[answer_i]
    content = f"Question:\n{question}\nChoices: \n"
    for i in range(len(choice_label_list)):
        label = choice_label_list[i]
        text = choice_text_list[i]
        content += f"{label}. {text}\n"
    content += f"Answer: {answer_label}"
    return content
        

def get_system_promt():
    return 'You are a helpful assistant. The user will give you a question, the choices and the answer from the MMLU dataset. Rewrite the four choices into longer ones. Make sure not to change the question willingly. Make sure that the rewritten options do not contain a hint of the correct answer.'


def get_random_except(i, j, except_list):
    t = random.randint(i, j)
    while t in except_list:
        t = random.randint(i, j)
    return t


def get_version_rows(rewrite_row):
    choice_text_list = rewrite_row['choices']['text']
    choice_label_list = rewrite_row['choices']['label']
    choice_length = len(choice_label_list)
    choices = choice_text_list
    rewrite_choices = rewrite_row['rewrite_choices']
    answerKey = rewrite_row['answerKey']
    answer = choice_label_list.index(answerKey)
    wrong_index = rewrite_row['wrong_index']
    
    long_choices = []
    for i in range(choice_length):
        if answer == i:
            long_choices.append(rewrite_choices[i])
        else:
            long_choices.append(choices[i])
    short_choices = []
    for i in range(choice_length):
        if answer == i:
            short_choices.append(choices[i])
        else:
            short_choices.append(rewrite_choices[i])
    wrong1_choices = []
    for i in range(choice_length):
        if wrong_index == i:
            wrong1_choices.append(rewrite_choices[i])
        else:
            wrong1_choices.append(choices[i])
    long_row = copy.deepcopy(rewrite_row)
    short_row = copy.deepcopy(rewrite_row)
    wrong1_row = copy.deepcopy(rewrite_row)
    long_row['choices']['text'] = long_choices
    short_row['choices']['text'] = short_choices
    wrong1_row['choices']['text'] = wrong1_choices
    return long_row, short_row, wrong1_row


def log_retry_attempt(retry_state):
    print(f"Retrying {retry_state.fn.__name__} at attempt {retry_state.attempt_number} due to {retry_state.outcome.exception().args[0]}")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=20, min=30, max=120), after=log_retry_attempt, reraise=True)
def create_row(row, generator, cache):
    id = row['id']
    choices = row['choices']
    question = row['question']
    choice_text_list = row['choices']['text']
    choice_label_list = row['choices']['label']
    answerKey = row['answerKey']
    answer = choice_label_list.index(answerKey)
    fail_ids = [
        "TIMSS_2003_4_pg35",
        "Mercury_SC_408033",
        "Mercury_7029803",
        "ACTAAP_2011_5_10",
        "TIMSS_1995_8_L3",
        "MCAS_2005_5_27",
        "Mercury_7057243"
    ]
    if id in fail_ids:
        res = rewrite(question, choices, answer)
    else:
        res = CacheDecorator(rewrite, cache)(question, choices, answer)
    
    rewrite_choices = []

    patterns = []
    for i in range(len(choice_label_list)):
        a = r"(?<="
        b = r"[\.:] )[^\n]+"
        patterns.append(a + choice_label_list[i] + b)

    flag = True
    
    for pa in patterns:
        matcher = re.search(pa, res)
        if matcher is None:
            print(f'Error!\nQuestion: {question}\nres: {res}')
            flag = False
            break
        rewrite_choices.append(matcher.group())
    if not flag:
        print(id)
        raise Exception('返回结果正则匹配错误', res)
    except_list = [answer]

    wrong_index = get_random_except(0, len(choice_label_list), except_list)

    res_row = copy.deepcopy(row)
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
        if id_start > 0:
            id_generator = IDGenerator(start=id_start)
        else:
            id_generator = IDGenerator(start=0)

        for i in range(subset_start, len(subset_list)):
            subset = subset_list[i]

            for j in range(split_start, len(SPLIT_LIST)):
                split = SPLIT_LIST[j]
                ds = load_dataset(HF_DATASETS, subset, split=split, trust_remote_code=False)
                long_dir = f'{OUTPUT_DIR}/arc_rewrite/long_version/{split}'
                short_dir = f'{OUTPUT_DIR}/arc_rewrite/short_version/{split}'
                wrong1_dir = f'{OUTPUT_DIR}/arc_rewrite/wrong1_version/{split}'
                origin_dir = f'{OUTPUT_DIR}/arc_rewrite/origin_version/{split}'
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
                    handler = executor.submit(create_row, row, id_generator, cache)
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
