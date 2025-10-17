import requests
import json
import time
from tqdm import tqdm  
import pandas as pd


def get_output(input_text, model):
    API_KEY = ""
    url = "https://api.360.cn/v1/chat/completions"

    payload = json.dumps({
      "model": model,
      "messages": [
        {
          "role": "system",
          "content": "You are ChatGPT, a large language model trained by OpenAI, based on the GPT-4 architecture."
        },

        {
          "role": "user",
          "content": f"""Substitute nouns in the mathematical problems creatively to prevent students from memorizing solutions. The replacements should be done in three levels:
Level 1: Replace nouns with semantically similar words (e.g., 'apple' becomes 'banana').
Level 2: Replace nouns with words that differ in meaning but are still within the realm of common sense (e.g., 'apple' becomes 'elephant').
Level 3: Replace nouns with highly imaginative and fantastical words (e.g., 'apple' becomes 'alien gemstone').
Apart from replacing nouns, maintain the original word order, sentence structure, and do not add or remove any sentences.
Give three modified sentences, one for each level, separated by '###'. This is the original question: {input_text}"""
        }     
      ],
      "stream": False,
      "temperature": 0.1,
      "max_tokens": 4096,
      "top_p": 1,
      "top_k": 0,
      "repetition_penalty": 0,
      "num_beams": 1,
      "user": "andy"
    })
    headers = {
      'Authorization': API_KEY,
      'Content-Type': 'application/json'
    }

    response = requests.request("POST", url, headers=headers, data=payload)
    response_json = json.loads(response.text)
    return response_json["choices"][0]["message"]["content"]


df_gsm8k_main_test = pd.read_parquet('datasets/gsm8k/main/test-00000-of-00001.parquet')


output_file = 'processed_questions-gpt4o-mini.csv'
df_output = pd.DataFrame(columns=['question', 'question_new_1', 'question_new_2', 'question_new_3'])



with open(output_file, 'w', newline='', encoding='utf-8') as file:

    file.write('question_new_1\x01question_new_2\x01question_new_3\x01question\n')

    for i in tqdm(range(len(df_gsm8k_main_test)), desc="Processing"):
        question = df_gsm8k_main_test.loc[i, 'question']
        success = False

        while not success:
            try:
                response_text = get_output(question, "gpt-4o-mini")
                parts = [x.strip() for x in response_text.split('###')]
                if len(parts) != 3:
                    raise ValueError(f"Unexpected response format: {response_text}")

                question_new_1, question_new_2, question_new_3 = parts
                df_output.loc[i] = [question, question_new_1, question_new_2, question_new_3]

                file.write(f"{question_new_1}\x01{question_new_2}\x01{question_new_3}\x01{question}\n")
                file.flush()
                time.sleep(2)
                success = True

            except (KeyError, ValueError, requests.exceptions.RequestException) as e:
                print(f"Error: {e} - Retrying in 5s...")
                time.sleep(5)





df_semantic = pd.read_csv('processed_questions-gpt4o-mini.csv', sep='\x01')

for level in [1, 2, 3]:
    df_modified = df_gsm8k_main_test.copy()
    df_modified['question'] = df_semantic[f'question_new_{level}']
    df_modified.to_parquet(f'datasets/gsm8k_nounreplace_semantic{level}/main/test-00000-of-00001.parquet')