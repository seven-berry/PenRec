import os
import argparse
import time
import torch
import random
import numpy as np


class Config:
    def __init__(self):
        parser = self.parse_argument()
        self.attr_dict = dict(vars(parser.parse_args()))
        for attr in self.attr_dict:
            setattr(self, attr, self.attr_dict[attr])  # getattr(self, attr)
        print(self.attr_dict)

        self.seed = self.seed if self.seed >= 0 else int(time.time())
        self.attr_dict['seed'] = self.seed
        self.set_random_seed()

        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '1024'

    @staticmethod
    def parse_argument():
        parser = argparse.ArgumentParser(description='news recommendation')

        # Training config
        parser.add_argument('--mind_type', type=str, default='small', choices=['small', 'large'])
        parser.add_argument('--mode', type=str, default='train', choices=['train', 'dev', 'test'])
        parser.add_argument('--seed', type=int, default=0, help='random number')

        parser.add_argument('--batch_size', type=int, default=4)
        parser.add_argument('--lr', type=float, default=3e-5)  # 1e-4
        parser.add_argument('--epochs', type=int, default=10)
        parser.add_argument('--early_stop_epoch', type=int, default=3)

        # Dataset config
        parser.add_argument('--word_threshold', type=int, default=3)
        parser.add_argument('--tokenizer', type=str, default='MIND', choices=['MIND', 'NLTK'], )
        parser.add_argument('--max_title_len', type=int, default=30)
        parser.add_argument('--max_abstract_len', type=int, default=100)
        parser.add_argument('--max_session_len', type=int, default=50)

        # Model config
        parser.add_argument('--word_embed_dim', type=int, default=300)
        parser.add_argument('--news_embed_dim', type=int, default=400)
        parser.add_argument('--head_num', type=int, default=20)
        parser.add_argument('--head_dim', type=int, default=20)
        parser.add_argument('--attn_dim', type=int, default=200)

        parser.add_argument('--llm_adaptor', type=str, default='moe', choices=['moe', 'mlp'])
        parser.add_argument('--llm_vec_dim', type=int, default=4096)

        parser.add_argument('--expert_dim', type=int, default=512)
        parser.add_argument('--expert_num', type=int, default=18)
        parser.add_argument('--expert_llm_dim', type=int, default=1024)
        parser.add_argument('--exp_share_num', type=int, default=2)
        parser.add_argument('--exp_specif_num', type=int, default=6)

        parser.add_argument('--alpha', type=float, default=0.01)
        parser.add_argument('--npratio', type=int, default=4)
        parser.add_argument('--dropout_rate', type=float, default=0.2)

        # parser.add_argument('--graph_dim', type=int, default=128)
        # parser.add_argument('--num_layers', type=int, default=4)
        # parser.add_argument('--user_neigh', type=int, default=20, help='neighbor of user')
        # parser.add_argument('--news_neigh', type=int, default=30, help='neighbor of news')
        # parser.add_argument('--vert_neigh', type=int, default=50, help='neighbor of vert')

        # parser.add_argument('--weight_decay', type=float, default=1e-4, help='optimizer')
        # parser.add_argument('--gradient_clip_norm', type=int, default=4)

        return parser

    def set_random_seed(self):
        gpu_available = torch.cuda.is_available()
        assert gpu_available, 'GPU is not available'
        torch.cuda.set_device(0)

        torch.manual_seed(self.seed)  # CPU
        torch.cuda.manual_seed(self.seed)  # GPU
        random.seed(self.seed)
        np.random.seed(self.seed)
        os.environ['PYTHONHASHSEED'] = str(self.seed)

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    config = Config()
