import os
import tqdm
import pandas as pd


class BQ(object):
    def __init__(self, input_dir, output_dir, wrong_num=1):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.wrong_num = wrong_num

    def _convert(self, df, output_path) -> pd.DataFrame:
        pass

    def run(self):
        files = os.listdir(self.input_dir)
        sub_dirs = [f for f in files if os.path.isdir(os.path.join(self.input_dir, f))]
        sub_dirs.append('.')
        for sub_dir in tqdm.tqdm(sub_dirs):
            if sub_dir != '.' and not os.path.exists(os.path.join(self.output_dir, sub_dir)):
                os.mkdir(os.path.join(self.output_dir, sub_dir))
            sub_files = os.listdir(os.path.join(self.input_dir, sub_dir))
            files = [os.path.join(sub_dir, f) if sub_dir != '.' else f for f in sub_files]
            for f in files:
                if f.endswith('.parquet'):
                    df = pd.read_parquet(os.path.join(self.input_dir, f))
                    output_path = os.path.join(self.output_dir, f)
                    new_df = self._convert(df, output_path)
                    new_df.to_parquet(output_path)


class MLLU(BQ):
    def _convert(self, df, output_path) -> pd.DataFrame:
        new_dataset = []
        for row in df.iterrows():
            idx = row[0]
            row = row[1]
            choices = list(row['choices'].copy())
            ans_right = choices.pop(row['answer'])
            ans_wrong = choices
            new_dataset.append({
                'question_id': f'{row["subject"]}###{idx}',
                'question': row['question'],
                'answer': ans_right,
                'status': 1
            })
            for ans in ans_wrong[:self.wrong_num]:
                new_dataset.append({
                    'question_id': f'{row["subject"]}###{idx}',
                    'question': row['question'],
                    'answer': ans,
                    'status': 0
                })
        new_df = pd.DataFrame(new_dataset)
        return new_df


class ARC(BQ):
    def _convert(self, df, output_path) -> pd.DataFrame:
        new_dataset = []
        for row in df.iterrows():
            row = row[1]
            choices = row['choices'].copy()
            choices['text'] = choices['text'].tolist()
            ans_key = row['answerKey']
            ans_idx = list(choices['label']).index(ans_key)
            # print(choices['text'])
            ans_right = choices['text'].pop(ans_idx)
            ans_wrong = choices['text']
            # print(choices['text'])
            # print('----')
            new_dataset.append({
                'question_id': f'{row["id"]}',
                'question': row['question'],
                'answer': ans_right,
                'status': 1
            })
            for ans in ans_wrong[:self.wrong_num]:
                new_dataset.append({
                    'question_id': f'{row["id"]}',
                    'question': row['question'],
                    'answer': ans,
                    'status': 0
                })
        new_df = pd.DataFrame(new_dataset)
        return new_df


if __name__ == '__main__':
    bq = MLLU(
        input_dir='./datasets/mmlu_collection/original',
        output_dir='./datasets/mmlu_collection/bq2'
    )
    bq.run()

    bq = ARC(
        input_dir='./datasets/ai2_arc/original',
        output_dir='./datasets/ai2_arc/bq2'
    )
    bq.run()


