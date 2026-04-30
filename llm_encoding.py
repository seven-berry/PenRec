import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

folder = os.path.dirname(__file__)  # /src
root = os.path.dirname(os.path.dirname(folder))
data_root = os.path.join(os.path.dirname(folder), 'data')

mind_small = os.path.join(data_root, 'MIND-small')
mind_large = os.path.join(data_root, 'MIND-large')

# /ChatGLM3/chatglm3-6b-32k
glm3_path = os.path.join(os.path.dirname(root), 'ChatGLM3', 'chatglm3-6b-32k')
glm4_path = os.path.join(data_root, 'GLM-4-9B-Chat')


def construct_news_contents(x):
    return "news article:\n[title] " + str(x["title"]) + "\n[abstract] " + str(
        x["abstract"]) + "\n[category] " + str(x["vert"] + '\n[subcategory] ' + str(x['subvert']))


def construct_user_contents(user, news_dict, max_len=100):
    clicks = user['history'].split()[-max_len:]
    prompt = "User's click history:"
    for index, nid in enumerate(clicks):
        prompt += '\n(' + str(index + 1) + ') ' + str(news_dict[nid])
    return prompt


class MINDReader:
    def __init__(self, mind):
        self.dataset = os.path.join(data_root, 'MIND-small') \
            if mind == 'small' else os.path.join(data_root, 'MIND-large')

        self.news_file = os.path.join(data_root, mind, 'news_items.tsv')
        self.user_file = os.path.join(data_root, mind, 'user_items.tsv')

    def read_news_data(self, mode):
        return pd.read_csv(
            os.path.join(self.dataset, mode, 'news.tsv'),
            sep='\t', encoding="utf-8",
            names=['nid', 'vert', 'subvert', 'title', 'abstract', 'url', 'en_title', 'en_abs'],
            usecols=['nid', 'vert', 'subvert', 'title', 'abstract'],
        )

    def read_user_data(self, mode):
        return pd.read_csv(
            os.path.join(self.dataset, mode, 'behaviors.tsv'),
            sep='\t', encoding="utf-8",
            names=['imp', 'uid', 'timestamp', 'history', 'impressions'],
            usecols=['uid', 'history','impressions'],
        )

    def merge_news_data(self):
        news_items = []
        for mode in ['train', 'dev', 'test']:
            news_data = self.read_news_data(mode)
            news_items.append(news_data)

        news_df = pd.concat(news_items, ignore_index=True)
        news_df.drop_duplicates(['nid'], inplace=True, ignore_index=True)  # 65238
        news_df.to_csv(self.news_file, sep='\t', header=False, index=False)
        # news_df['prompt'] = news_df.apply(construct_news_contents, axis=1)

    def merge_user_data(self):
        user_items = []
        for mode in ['train', 'dev', 'test']:
            user_data = self.read_user_data(mode)
            user_items.append(user_data)

        user_df = pd.concat(user_items, ignore_index=True)  # 230117
        user_df.drop_duplicates(['uid', 'history'], inplace=True, ignore_index=True)  # 94057
        user_df.dropna(axis=0, subset=['history'], inplace=True)  # 91935
        user_df.to_csv(self.user_file, sep='\t', header=False, index=False)
        # user_df = self.construct_user_prompts(news_file, user_df)

    @staticmethod
    def construct_user_prompts(news_file, user_df):
        news_items = pd.read_csv(
            news_file, sep='\t', encoding="utf-8",
            names=['nid', 'vert', 'subvert', 'title', 'abstract', 'prompt'],
        )
        news_dict = dict(zip(news_items['nid'], news_items['title']))
        user_df['prompt'] = user_df.apply(
            construct_user_contents, args=(news_dict,), axis=1)
        return user_df


class ItemGeneration:
    def __init__(self, glm_path, mind):
        self.dir = os.path.join(data_root, mind)
        self.news_vec_file = os.path.join(self.dir, 'news_llm_emb.pkl')
        self.news_id_file = os.path.join(self.dir, 'news_id_dict.csv')
        self.glm_path = glm_path

    @staticmethod
    def read_news_data(file_path):
        return pd.read_csv(
            file_path,
            sep='\t', encoding="utf-8",
            names=['nid', 'vert', 'subvert', 'title', 'abstract', 'prompt'],
        )

    def load_news_data(self, file_path):
        news_data = self.read_news_data(file_path)  # (65238, 6)
        news_ids = news_data['nid'].tolist()
        news_prompts = news_data["prompt"].tolist()
        return news_ids, news_prompts

    def acquire_items_embed(self, ids, prompts, batch_size=1):
        item_vecs = []
        torch.cuda.empty_cache()
        dataloader = DataLoader(prompts, batch_size, shuffle=False)

        tokenizer = AutoTokenizer.from_pretrained(self.glm_path, trust_remote_code=True)
        model = AutoModel.from_pretrained(self.glm_path, trust_remote_code=True).half().cuda()
        model.eval()

        with torch.no_grad():
            for batch_data in tqdm(dataloader):
                torch.cuda.empty_cache()
                inputs = tokenizer(batch_data, padding=True, truncation=True, return_tensors="pt",
                                   return_attention_mask=True).to(model.device)
                mask = inputs['attention_mask']
                outputs = model.transformer(**inputs, output_hidden_states=True, return_dict=True)
                hidden_states = outputs.last_hidden_state.transpose(1, 0)  # (1, seq, 4096)

                vec = ((hidden_states * mask.unsqueeze(-1)).sum(1) / mask.sum(1).unsqueeze(-1)).detach().cpu()
                # vec = np.mean(hidden_states.detach().cpu().numpy(), axis=1)
                item_vecs.extend(vec.numpy())  # (4096, )

        item_vecs_dict = self.swap_item_vecs(ids, item_vecs)
        with open(self.news_vec_file, 'wb') as file:
            pickle.dump(item_vecs_dict, file)

    @staticmethod
    def swap_item_vecs(item_ids, item_vecs):
        item_vec_dict = {xid: vec for xid, vec in zip(item_ids, item_vecs)}
        return item_vec_dict

    def form_news_matrix(self):
        news_vecs_dict = _load_pickle(self.news_vec_file)  # 65238
        news_id_dict = _load_csv(self.news_id_file)  # 65239

        news_matrix = np.zeros([len(news_id_dict), 4096], dtype=np.float32)
        for nix, vec in news_vecs_dict.items():
            news_matrix[news_id_dict[nix]] = vec

        # item_float = news_llm_matrix.astype(np.float32)
        np.save(os.path.join(self.dir, 'news_llm_matrix.npy'), news_matrix)


class UserGeneration:
    def __init__(self, mind):
        self.dir = os.path.join(data_root, mind)
        dataset = os.path.join(data_root, 'MIND-%s' % mind)
        self.datasets = [os.path.join(dataset, mode) for mode in ['train', 'dev', 'test']]

        self.news_vec_file = os.path.join(self.dir, 'news_llm_emb.pkl')
        self.news_vecs_dict = _load_pickle(self.news_vec_file)  # 65238
        self.user_id_file = os.path.join(self.dir, 'user_id_dict.csv')

    @staticmethod
    def read_user_data(file_path):
        return pd.read_csv(
            file_path, sep='\t', encoding="utf-8",
            names=['uid', 'history'],
        )

    def load_user_data(self, file_path):
        user_data = self.read_user_data(file_path)  # (91935, 3)
        user_ids = user_data['uid'].tolist()
        user_clicks = user_data["history"].tolist()
        return user_ids, user_clicks

    def form_user_embed(self, ids, clicks, top_k=20):
        user_id_dict = _load_csv(self.user_id_file)  # 94058
        user_matrix = np.zeros([len(user_id_dict), 4096], dtype=np.float32)

        user_click_dict = dict(zip(ids, clicks))  # 91935
        news_top_vec = self._embed_popular_news(top_k)

        for uid, uix in user_id_dict.items():
            if uid in user_click_dict:
                user_matrix[uix] = self._embed_click_news(user_click_dict[uid])
            elif uid != '<UNK>':
                noise = np.random.normal(loc=0, scale=0.1, size=4096)
                user_matrix[uix] = noise + news_top_vec

        # item_float = user_matrix.astype(np.float32)
        np.save(os.path.join(self.dir, 'user_llm_matrix.npy'), user_matrix)

    def _embed_click_news(self, history, max_len=50):
        click_ids = history.strip().split()[-max_len:]
        click_embed = [self.news_vecs_dict[nid] for nid in click_ids]
        news_mean_vec = np.mean(np.array(click_embed), axis=0)  # (4096,)
        return news_mean_vec

    def _catch_popular_news(self, top_k=20):
        news_count = dict()
        for prefix in self.datasets:
            with open(os.path.join(prefix, 'behaviors.tsv'), 'r', encoding='utf-8') as f:
                user_data = f.readlines()  # 126695, 30270, 73152

            for line in user_data:
                imp, uid, time, history, impressions = line.strip().split('\t')
                clicks = [x for x in history.split()]
                for news in clicks:
                    news_count[news] = news_count[news] + 1 if news in news_count else 1

        news_count = sorted(news_count.items(), key=lambda x: x[1], reverse=True)
        print(len(news_count))  # list 44908
        top_k_news = dict(news_count[:top_k])  # dict
        return top_k_news

    def _embed_popular_news(self, top_k):
        top_k_news = self._catch_popular_news(top_k)
        top_news_ids = list(top_k_news.keys())
        top_k_embed = [self.news_vecs_dict[nid] for nid in top_news_ids]
        news_mean_vec = np.mean(np.array(top_k_embed), axis=0)  # (4096,)
        return news_mean_vec


class PostProcess:
    def __init__(self, mind):
        self.dir = os.path.join(data_root, mind)
        dataset = os.path.join(data_root, 'MIND-%s' % mind)
        self.datasets = [os.path.join(dataset, mode) for mode in ['train', 'dev', 'test']]

        self.news_vec_file = os.path.join(self.dir, 'news_llm_emb.pkl')
        self.news_id_file = os.path.join(self.dir, 'news_id_dict.csv')

        self.user_vec_file = os.path.join(self.dir, 'user_llm_emb.pkl')
        self.user_id_file = os.path.join(self.dir, 'user_id_dict.csv')

    def cold_start_user(self):
        user_vecs_dict = _load_pickle(self.user_vec_file)  # 91935
        user_id_dict = _load_csv(self.user_id_file)  # 94058

        all_users = list(user_id_dict.keys())
        all_warm_users = list(user_vecs_dict.keys())
        all_cold_users = list(set(all_users) - set(all_warm_users))
        print(len(all_cold_users))  # 2123

    def merge_user_embed(self):
        user_dir = os.path.join(self.dir, 'user')
        all_item_vecs = dict()
        for filename in os.listdir(user_dir):
            filepath = os.path.join(user_dir, filename)
            if os.path.isfile(filepath):
                with open(filepath, "rb") as file:
                    each_dict = pickle.load(file)  # 10000
                all_item_vecs.update(each_dict)

        print(len(all_item_vecs))
        with open(os.path.join(user_dir, 'user_llm_emb.pkl'), 'wb') as f:
            pickle.dump(all_item_vecs, f)


def _load_pickle(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)


def _load_csv(filename):
    df = pd.read_csv(filename, encoding="utf-8", names=['id', 'index'])
    return dict(zip(df['id'].tolist(), df['index'].tolist()))


if __name__ == '__main__':
    mind_type = 'small'

    MINDReader(mind='small').merge_user_data()
    # reader.make_user_data(news_file, user_file)

    # simulator = ItemGeneration(mind_type)
    # news_ids, news_prompts = simulator.load_news_data(news_file)
    # simulator.acquire_items_embed(news_ids, news_prompts, batch_size=1)
    # simulator.form_news_matrix()
    #
    # simulator = UserGeneration(mind_type)
    # user_ids, user_clicks = simulator.load_user_data(user_file)
    # simulator.form_user_embed(user_ids, user_clicks, top_k=20)
