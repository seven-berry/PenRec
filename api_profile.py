import os
import json
import pandas as pd
import requests
from openai import OpenAI

base_url = "http://127.0.0.1:8000/v1/"
client = OpenAI(api_key="EMPTY", base_url=base_url)


class CSI:
    DEFAULT = "\033[0m"
    RED = '\033[31m'
    GREEN_L = "\033[92m"


def _load_txt_file(file_path):
    with open(file_path, "r", encoding='utf-8') as f:
        return f.read()


def _load_json_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


class Reader:
    def __init__(self, root, mind: str):
        self.dataset = '../data/MIND-small' \
            if mind == 'small' else '../data/MIND-large'

        self.news_file = os.path.join(root, 'news_prompts.json')
        self.user_file = os.path.join(root, 'user_prompts.json')

    @staticmethod
    def _process_profile(file_path):
        profiles = dict()
        raw_data = _load_json_file(file_path)

        for line in raw_data:
            content = json.loads(line['summary'])
            profiles[line['id']] = content['summary']
        return profiles


class UserReader(Reader):
    def __init__(self, root, mind: str):
        super(UserReader, self).__init__(mind, root)

    def read_user_data(self, mode):
        return pd.read_csv(
            os.path.join(self.dataset, mode, 'behaviors.tsv'),
            sep='\t', encoding="utf-8",
            names=['imp', 'uid', 'timestamp', 'history', 'impressions'],
            usecols=['uid', 'history'],
        )

    @staticmethod
    def _user_prompts(x, news_dict, max_len=50):
        clicks = x['history'].split()[-max_len:]
        return [news_dict[nid] for nid in clicks]

    def construct_user_prompts(self, news_profile):
        user_items = []
        for mode in ['train', 'dev', 'test']:
            user_data = self.read_user_data(mode)
            user_items.append(user_data)

        user_df = pd.concat(user_items, ignore_index=True)  # 230117
        user_df.drop_duplicates(['uid', 'history'], inplace=True, ignore_index=True)  # 94057
        user_df.dropna(axis=0, subset=['history'], inplace=True)  # 91935

        news_items = self._process_profile(news_profile)
        user_df['prompt'] = user_df.apply(self._user_prompts, args=(news_items,), axis=1)

        user_dict = dict(zip(user_df['uid'].tolist(), user_df['prompt'].tolist()))
        with open(self.user_file, 'w', encoding='utf-8') as f:
            json.dump(user_dict, f)


class NewsReader(Reader):
    def __init__(self, root, mind: str):
        super(NewsReader, self).__init__(mind, root)

    def read_news_data(self, mode):
        return pd.read_csv(
            os.path.join(self.dataset, mode, 'news.tsv'),
            sep='\t', encoding="utf-8",
            names=['nid', 'vert', 'subvert', 'title', 'abstract', 'url', 'en_title', 'en_abs'],
            usecols=['nid', 'vert', 'subvert', 'title', 'abstract'],
        )

    @staticmethod
    def _news_prompts(x):
        return {'title': x["title"], 'abstract': x["abstract"],
                'category': x["vert"], 'subcategory': x['subvert']}

    def construct_news_prompts(self):
        news_items = []
        for mode in ['train', 'dev', 'test']:
            news_data = self.read_news_data(mode)
            news_items.append(news_data)

        news_df = pd.concat(news_items, ignore_index=True)
        news_df.drop_duplicates(['nid'], inplace=True, ignore_index=True)  # 65238
        news_df.fillna('None', inplace=True)

        news_df['prompt'] = news_df.apply(self._news_prompts, axis=1)
        news_dict = dict(zip(news_df['nid'].tolist(), news_df['prompt'].tolist()))
        with open(self.news_file, 'w', encoding='utf-8') as f:
            json.dump(news_dict, f)


class ChatOpenAI:
    def __init__(self, root):
        self.news_res = os.path.join(root, 'news_profile.json')
        self.user_res = os.path.join(root, 'user_profile.json')

    @staticmethod
    def _simple_chat(sys, ins):
        xid, prompt = ins
        response = client.chat.completions.create(
            model="chatglm3-6b",
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": prompt},
            ],
            max_tokens=256, temperature=0.8,
            presence_penalty=1.1, top_p=0.8
        )
        content = response.choices[0].message.content
        result = {'id': xid, 'summary': content}
        return result

    def chat_response(self, sys_file, prop_file, mode: str):
        count, results = 0, []
        sys = _load_txt_file(sys_file)
        prompts = _load_json_file(prop_file)  # dict

        for idx, prompt in prompts.items():
            ins = (idx, str(prompt))
            print(CSI.RED + "Input Prompt:" + CSI.DEFAULT + str(prompt))

            res = self._simple_chat(sys, ins)
            results.append(res)

            count += 1
            print(CSI.RED + "Response %d:" % count)
            print(CSI.DEFAULT + str(res) + '\n')

        file = self.news_res if mode == 'news' else self.user_res
        with open(file, 'w', encoding='utf-8') as f:
            json.dump(results, f)


class ChatRequest:
    def __init__(self, root):
        self.news_res = os.path.join(root, 'news_profile.json')
        self.user_res = os.path.join(root, 'user_profile.json')

    @staticmethod
    def _client_chat_completions_create(messages, use_stream=False):
        data = {
            "model": "chatglm3-6b",
            "messages": messages, "stream": use_stream,
            "max_tokens": 256, "temperature": 0.8, "presence_penalty": 1.1, "top_p": 0.8,
        }
        response = requests.post(f"{base_url}/v1/chat/completions", json=data)
        decoded_line = response.json()
        content = decoded_line.get("choices", [{}])[0].get("message", "").get("content", "")
        return content

    def _post_chat_request(self, sys, ins):
        xid, prompt = ins
        content = self._client_chat_completions_create(
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": prompt}
            ]
        )
        result = {'id': xid, 'summary': content}
        return result

    def chat_response(self, sys_file, prop_file, mode: str):
        count, results = 0, []
        sys = _load_txt_file(sys_file)
        prompts = _load_json_file(prop_file)  # dict

        for idx, prompt in prompts.items():
            ins = (idx, prompt)
            res = self._post_chat_request(sys, ins)
            results.append(res)

            count += 1
            print(CSI.RED + "Response %d:\n" % count)
            print(CSI.DEFAULT + str(res) + '\n')

        file = self.news_res if mode == 'news' else self.user_res
        with open(file, 'w', encoding='utf-8') as f:
            json.dump(results, f)


if __name__ == '__main__':
    folder = os.path.dirname(__file__)

    reader = NewsReader(folder, mind='small')
    reader.construct_news_prompts()

    glm = ChatOpenAI(folder)
    glm.chat_response(sys_file=os.path.join(folder, 'news_sys.txt'),
                      prop_file=os.path.join(folder, 'news_prompts.json'),
                      mode='news')
