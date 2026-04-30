import os
import re
from nltk.tokenize import word_tokenize
import pickle
import collections
import torch
import torch.utils.data as data
import numpy as np
import pandas as pd
from config import Config
from utils import news_sample

folder = os.path.dirname(__file__)
pattern = re.compile(r"[\w]+|[.,!?;|]")
data_root = os.path.join(os.path.dirname(folder), 'data')  # /data


class BaseData:
    def __init__(self, config: Config):
        self.config = config
        self.mind_type = config.mind_type
        dataset = os.path.join(data_root, 'MIND-%s' % self.mind_type)
        self.datasets = [os.path.join(dataset, mode) for mode in ['train', 'dev', 'test']]
        # self.prepare_mind_dataset(self.datasets)

    def prepare_mind_dataset(self, datasets):
        if not all(list(map(os.path.exists, datasets))):
            exec('prepare_mind_%s()' % self.mind_type)

    @staticmethod
    def read_news_data(prefix):
        return pd.read_csv(
            os.path.join(prefix, 'news.tsv'),
            sep='\t', encoding="utf-8",
            names=['nid', 'vert', 'subvert', 'title', 'abs', 'url', 'en_t', 'en_abs'],
            usecols=['nid', 'vert', 'subvert', 'title', 'abs'],
        )

    @staticmethod
    def read_user_data(prefix):
        return pd.read_csv(
            os.path.join(prefix, 'behaviors.tsv'),
            sep='\t', encoding="utf-8",
            names=['imp', 'uid', 'timestamp', 'history', 'impressions'],
            usecols=['uid', 'history', 'impressions'],
        )


class MINDUtils(BaseData):
    def __init__(self, config: Config):
        super().__init__(config)
        self.root = os.path.join(data_root, self.mind_type)
        self._init_util_file_path(self.root)
        self.process_data_utils()

    def _init_util_file_path(self, root):
        self.data_file = {
            'news_file': os.path.join(root, 'news_data.npz'),
            'user_file': os.path.join(root, 'user_data.pkl'),
        }
        self.utils_file = {
            'user_id_file': os.path.join(root, 'user_id_dict.csv'),
            'news_id_file': os.path.join(root, 'news_id_dict.csv'),
            'vert_file': os.path.join(root, 'vert_dict.csv'),
            'subvert_file': os.path.join(root, 'vert_sub_dict.csv'),
            'word_file': os.path.join(root, 'word_dict.csv'),
            'word_embed_file': os.path.join(root, 'word_embed_matrix.npy'),
        }

    def process_data_utils(self):
        if not all(list(map(os.path.exists, self.utils_file.values()))):
            self.word_counter = collections.Counter()
            self.generate_user_utils(self.datasets)
            self.generate_news_utils(self.datasets)

    def generate_user_utils(self, datasets):
        user_items = []
        for prefix in datasets:
            user_data = self.read_user_data(prefix)
            user_items.append(user_data)

        df = pd.concat(user_items, ignore_index=True)  # 230117
        df.drop_duplicates(['uid', 'history'], inplace=True, ignore_index=True)

        uids = ['<UNK>'] + df['uid'].tolist()  # 94058
        user_id_dict = list(zip(uids, [i for i in range(len(uids))]))
        u_df = pd.DataFrame(user_id_dict)

        if not os.path.exists(self.utils_file['user_id_file']):
            u_df.to_csv(self.utils_file['user_id_file'],
                        encoding="utf-8", header=False, index=False)

    def generate_news_utils(self, datasets):
        news_items = []
        for prefix in datasets:
            news_data = self.read_news_data(prefix)
            news_items.append(news_data)

        df = pd.concat(news_items, ignore_index=True)  # 144980
        df.drop_duplicates(['nid'], inplace=True, ignore_index=True)

        # --- news word to index ---
        sel_df = df[['title', 'abs']].fillna('', inplace=False)
        texts = sel_df['title'].tolist() + sel_df['abs'].tolist()
        self.generate_word_utils(texts)

        # --- news nid to index ---
        nids = ['<PAD>'] + df['nid'].tolist()  # 65239
        news_id_dict = list(zip(nids, [i for i in range(len(nids))]))
        n_df = pd.DataFrame(news_id_dict)

        if not os.path.exists(self.utils_file['news_id_file']):
            n_df.to_csv(self.utils_file['news_id_file'],
                        encoding="utf-8", header=False, index=False)

        # --- news vert to index ---
        verts = set(df['vert'].tolist())  # 18
        vert_dict = list(zip(list(verts), [i for i in range(1, len(verts) + 1)]))
        v_df = pd.DataFrame(vert_dict)

        if not os.path.exists(self.utils_file['vert_file']):
            v_df.to_csv(self.utils_file['vert_file'],
                        encoding="utf-8", header=False, index=False)

        sverts = set(df['subvert'].tolist())  # 270
        subvert_dict = list(zip(list(sverts), [i for i in range(1, len(sverts) + 1)]))
        v_df = pd.DataFrame(subvert_dict)

        if not os.path.exists(self.utils_file['subvert_file']):
            v_df.to_csv(self.utils_file['subvert_file'],
                        encoding="utf-8", header=False, index=False)

    def generate_word_utils(self, texts):
        for sentence in texts:
            tokens = pattern.findall(sentence.lower()) \
                if self.config.tokenizer == 'MIND' else word_tokenize(sentence.lower())
            self.count_words(tokens)

        word_and_num = [[word, self.word_counter[word]] for word in self.word_counter]
        word_and_num.sort(key=lambda x: x[1], reverse=True)  # 59464
        filter_word_list = list(filter(lambda x: x[1] >= self.config.word_threshold, word_and_num))

        words = ['<PAD>', '<UNK>'] + [w[0] for w in filter_word_list]  # 31108
        word_dict = list(zip(words, [i for i in range(len(words))]))
        w_df = pd.DataFrame(word_dict)  # 31110

        self.generate_word_embed(word_dict)
        if not os.path.exists(self.utils_file['word_file']):
            w_df.to_csv(self.utils_file['word_file'],
                        encoding="utf-8", header=False, index=False)

    def generate_word_embed(self, word_dict):
        from torchtext.vocab import GloVe
        glove = GloVe(name='840B', dim=300, cache='../data', max_vectors=10000000000)
        glove_stoi, glove_vectors = glove.stoi, glove.vectors  # (2196017, 300)

        glove_mean_vector = torch.mean(glove_vectors, dim=0, keepdim=False)
        word_embed_matrix = torch.zeros([len(word_dict), 300])
        for (word, wix) in word_dict:
            if wix == 0:  # <PAD>
                continue
            elif word in glove_stoi:
                word_embed_matrix[wix] = glove_vectors[glove_stoi[word]]
            else:  # no appear
                random_vector = torch.zeros(300)
                random_vector.normal_(mean=0, std=0.1)
                word_embed_matrix[wix] = random_vector + glove_mean_vector

        if not os.path.exists(self.utils_file['word_embed_file']):
            np.save(self.utils_file['word_embed_file'], word_embed_matrix)

    def count_words(self, tokens):
        for word in tokens:
            if word.isdigit():
                self.word_counter['<NUM>'] += 1
            else:
                self.word_counter[word] += 1


class MINDCorpus(MINDUtils):
    def __init__(self, config: Config):
        super().__init__(config)
        self.max_t_len = self.config.max_title_len
        self.max_abs_len = self.config.max_abstract_len

        self.load_utils_data()
        self.load_user_news_data(self.datasets)

    def load_utils_data(self):
        def _load_csv(file_path):
            df = pd.read_csv(file_path, encoding="utf-8", names=['id', 'index'])
            return dict(zip(df['id'].tolist(), df['index'].tolist()))

        self.user_id_dict = _load_csv(self.utils_file['user_id_file'])
        self.num_user = len(self.user_id_dict)  # 94058

        self.news_id_dict = _load_csv(self.utils_file['news_id_file'])
        self.num_news = len(self.news_id_dict)  # 65239

        self.vert_dict = _load_csv(self.utils_file['vert_file'])
        self.num_vert = len(self.vert_dict) + 1  # 18

        self.subvert_dict = _load_csv(self.utils_file['subvert_file'])
        self.num_subvert = len(self.subvert_dict) + 1  # 270

        self.word_dict = _load_csv(self.utils_file['word_file'])
        self.num_word = len(self.word_dict)  # 31110

    def load_user_news_data(self, datasets):
        # news meta data
        if not os.path.exists(self.data_file['news_file']):
            (self.news_vert, self.news_subvert, self.news_title, self.news_title_mask,
             self.news_abstract, self.news_abstract_mask) = self.init_news_data(datasets)
        else:  # load meta data
            news_data = np.load(self.data_file['news_file'], allow_pickle=True)
            self.news_vert = news_data['news_vert']  # (65239,)
            self.news_subvert = news_data['news_subvert']
            self.news_title = news_data['news_title'][:, :self.max_t_len]
            self.news_title_mask = news_data['news_title_mask'][:, :self.max_t_len]
            self.news_abstract = news_data['news_abstract'][:, :self.max_abs_len]
            self.news_abstract_mask = news_data['news_abstract_mask'][:, :self.max_abs_len]

        # user meta data
        if not os.path.exists(self.data_file['user_file']):
            self.trn_acts, self.dev_acts, self.tst_acts = self.init_user_data(datasets)
        else:  # load meta data
            with open(self.data_file['user_file'], 'rb') as file:
                user_data = pickle.load(file)
            self.trn_acts = user_data['train_behaviors']  # 189519
            self.dev_acts = user_data['dev_behaviors']  # 1222429
            self.tst_acts = user_data['test_behaviors']  # 2740998

    def init_news_data(self, datasets):
        news_vert = np.zeros([self.num_news], dtype=np.int32)
        news_subvert = np.zeros([self.num_news], dtype=np.int32)
        news_title = np.zeros([self.num_news, self.max_t_len], dtype=np.int32)
        news_title_mask = np.zeros([self.num_news, self.max_t_len], dtype=bool)
        news_abstract = np.zeros([self.num_news, self.max_abs_len], dtype=np.int32)
        news_abstract_mask = np.zeros([self.num_news, self.max_abs_len], dtype=bool)

        news_id_set, news_lines = {'<PAD>'}, []
        for prefix in datasets:
            with open(os.path.join(prefix, 'news.tsv'), 'r', encoding='utf-8') as f:
                news_data = f.readlines()
            for line in news_data:  # 51282, 42416
                nid, vert, subvert, title, abs, _, en_t, en_abs = line.strip().split('\t')
                if nid not in news_id_set:
                    news_id_set.add(nid)
                    news_lines.append(line)
        assert self.num_news == len(news_id_set), 'news num inconsistent.'

        for line in news_lines:
            nid, vert, subvert, title, abs, _, en_t, en_abs = line.strip().split('\t')
            nix = self.news_id_dict[nid]
            news_vert[nix] = self.vert_dict[vert]
            news_subvert[nix] = self.subvert_dict[subvert]

            if self.config.tokenizer == 'MIND':
                title_words = pattern.findall(title.lower())
                abs_words = pattern.findall(abs.lower())
            else:  # tokenizer == 'NLTK'
                title_words = word_tokenize(title.lower())
                abs_words = word_tokenize(abs.lower())

            # --- title word ---
            for wix in range(min(len(title_words), self.max_t_len)):
                word = title_words[wix]
                news_title_mask[nix, wix] = 1  # True
                if word.isdigit():
                    news_title[nix, wix] = self.word_dict['<NUM>']
                elif word in self.word_dict:
                    news_title[nix, wix] = self.word_dict[word]
                else:
                    news_title[nix, wix] = self.word_dict['<UNK>']

            # --- abstract word ---
            for wix in range(min(len(abs_words), self.max_abs_len)):
                word = abs_words[wix]
                news_abstract_mask[nix, wix] = 1  # True
                if word.isdigit():
                    news_abstract[nix, wix] = self.word_dict['<NUM>']
                elif word in self.word_dict:
                    news_abstract[nix, wix] = self.word_dict[word]
                else:
                    news_abstract[nix, wix] = self.word_dict['<UNK>']

        news_title_mask[0][0] = 1  # <PAD> news
        news_abstract_mask[0][0] = 1  # <PAD> news

        np.savez(self.data_file['news_file'], news_vert=news_vert, news_subvert=news_subvert,
                 news_title=news_title, news_title_mask=news_title_mask,
                 news_abstract=news_abstract, news_abstract_mask=news_abstract_mask)

        return (news_vert, news_subvert, news_title, news_title_mask,
                news_abstract, news_abstract_mask)

    def init_user_data(self, datasets):
        max_ses_len = self.config.max_session_len
        train_behaviors, dev_behaviors, test_behaviors = [], [], []

        for i, prefix in enumerate(datasets):
            with open(os.path.join(prefix, 'behaviors.tsv'), 'r', encoding='utf-8') as f:
                user_data = f.readlines()  # 126695, 30270, 73152

            for imp_index, line in enumerate(user_data):
                imp, uid, timestamp, history, imps = line.strip().split('\t')
                uix = self.user_id_dict[uid] if uid in self.user_id_dict else 0

                history = [self.news_id_dict[x] for x in history.split()]
                clicks = [0] * (max_ses_len - len(history)) + history[-max_ses_len:]
                clicks_mask = np.zeros([max_ses_len], dtype=bool)
                clicks_mask[-min(max_ses_len, len(history)):] = 1

                if i == 0:  # train 126695
                    impressions = {'pos': [], 'neg': []}
                    for candi in imps.split():
                        news, label = candi.split('-')
                        attr = 'pos' if int(label) == 1 else 'neg'
                        impressions[attr].append(self.news_id_dict[news])

                    for click in impressions['pos']:
                        train_behaviors.append([  # 189519
                            imp_index, uix, clicks, clicks_mask, click, impressions['neg']])

                elif i == 1:  # dev 30270
                    for candi in imps.split():
                        news, label = candi.split('-')
                        dev_behaviors.append([  # 1222429
                            imp_index, uix, clicks, clicks_mask, self.news_id_dict[news], int(label)])
                else:
                    for candi in imps.split():
                        news, label = candi.split('-')
                        test_behaviors.append([  # 2740998
                            imp_index, uix, clicks, clicks_mask, self.news_id_dict[news], int(label)])

        with open(self.data_file['user_file'], 'wb') as f:
            pickle.dump({'train_behaviors': train_behaviors, 'dev_behaviors': dev_behaviors,
                         'test_behaviors': test_behaviors}, f)
        return train_behaviors, dev_behaviors, test_behaviors


class TrainIterator(data.Dataset):
    def __init__(self, corpus: MINDCorpus):
        self.news_title = corpus.news_title  # (65239, 30)
        self.news_title_mask = corpus.news_title_mask

        self.npratio = corpus.config.npratio  # 4
        self.train_behaviors = corpus.trn_acts
        self.num_session = len(self.train_behaviors)  # 189519
        self.train_samples = np.zeros((self.num_session, self.npratio + 1), dtype=int)

    def train_negative_samples(self):
        for i, impression in enumerate(self.train_behaviors):
            self.train_samples[i][0] = impression[-2]  # click
            self.train_samples[i][1:] = news_sample(impression[-1], self.npratio)

    def __getitem__(self, index):
        train_behavior = self.train_behaviors[index]
        imp, uix = train_behavior[0], train_behavior[1]  # int
        candi_index = self.train_samples[index]  # (np+1,)
        click_index, click_mask = np.array(train_behavior[2]), train_behavior[3]  # (50,)

        # click input
        click_title = self.news_title[click_index]  # (50, 30)
        click_title_mask = self.news_title_mask[click_index]

        # candi input
        candi_title = self.news_title[candi_index]  # (5, 30)
        candi_title_mask = self.news_title_mask[candi_index]

        click_data = [click_index, click_mask, click_title, click_title_mask]
        candi_data = [candi_index, candi_title, candi_title_mask]

        return uix, click_data, candi_data

    def __len__(self):
        return self.num_session  #


class TestIterator(data.Dataset):
    def __init__(self, corpus: MINDCorpus, mode: str):
        self.news_title = corpus.news_title  # (65239, 30)
        self.news_title_mask = corpus.news_title_mask

        self.behaviors = corpus.dev_acts if mode == 'dev' else corpus.tst_acts
        self.num_session = len(self.behaviors)  # 1222429, 2740998

    def __getitem__(self, index):
        behavior = self.behaviors[index]  #
        imp, uix = behavior[0], behavior[1]  # int
        candi_index, label = np.array([behavior[-2]]), behavior[-1]  # int
        click_index, click_mask = np.array(behavior[2]), behavior[3]  # (50,)

        # click input
        click_title = self.news_title[click_index]  # (50, 30)
        click_title_mask = self.news_title_mask[click_index]

        # candi input
        candi_title = self.news_title[candi_index]  # (1, 30)
        candi_title_mask = self.news_title_mask[candi_index]

        click_data = [click_index, click_mask, click_title, click_title_mask]
        candi_data = [candi_index, candi_title, candi_title_mask]
        return uix, click_data, candi_data, imp, label

    def __len__(self):
        return self.num_session


