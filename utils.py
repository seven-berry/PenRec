import os
import requests
import math
import zipfile
# from retrying import retry
import shutil
from tqdm import tqdm
import numpy as np
import torch.nn as nn

URL_MIND_SMALL_TRAIN = (
    "https://recodatasets.z20.web.core.windows.net/newsrec/MINDsmall_train.zip"
)
URL_MIND_SMALL_VALID = (
    "https://recodatasets.z20.web.core.windows.net/newsrec/MINDsmall_dev.zip"
)
URL_MIND_LARGE_TRAIN = (
    "https://recodatasets.z20.web.core.windows.net/newsrec/MINDlarge_train.zip"
)
URL_MIND_LARGE_VALID = (
    "https://recodatasets.z20.web.core.windows.net/newsrec/MINDlarge_dev.zip"
)
URL_MIND_LARGE_TEST = (
    "https://recodatasets.z20.web.core.windows.net/newsrec/MINDlarge_test.zip"
)

URL_MIND = {
    "small": (URL_MIND_SMALL_TRAIN, URL_MIND_SMALL_VALID),
    "large": (URL_MIND_LARGE_TRAIN, URL_MIND_LARGE_VALID, URL_MIND_LARGE_TEST),
}

folder = os.path.dirname(os.path.dirname(__file__))
MIND_LARGE = os.path.join(folder, 'data', 'MIND-large')  # /data
MIND_SMALL = os.path.join(folder, 'data', 'MIND-small')


# @retry(wait_random_min=1000, wait_random_max=5000, stop_max_attempt_number=5)
def download_dataset(url, filepath):
    r = requests.get(url, stream=True, timeout=10)
    if r.status_code == 200:
        print(f'Downloading {url}')
        total_size = int(r.headers.get("content-length", 0))
        block_size = 1024
        num_iterables = math.ceil(total_size / block_size)

        with open(filepath, "wb") as file:
            for data in tqdm(r.iter_content(block_size), total=num_iterables,
                             unit="KB", unit_scale=True):
                file.write(data)
    else:
        print(f'problem downloading {url}')
        r.raise_for_status()


def extract_dataset(zip_src, dst_dir, clean_archive=False):
    fz = zipfile.ZipFile(zip_src, "r")
    for file in fz.namelist():
        fz.extract(file, dst_dir)

    print(f'Extracting {zip_src}.')
    if clean_archive:
        os.remove(zip_src)


def prepare_mind_large():
    download_mind_dataset(MIND_LARGE, 'large')
    process_mind_samples(MIND_LARGE)


def prepare_mind_small():
    download_mind_dataset(MIND_SMALL, 'small')
    process_mind_samples(MIND_SMALL)


def download_mind_dataset(mind_path, mind: str):
    root_path = os.path.join(mind_path, 'download')
    if mind == 'large':
        url_train, url_valid, url_test = URL_MIND['large']
        test_zip = os.path.join(root_path, url_test.split("/")[-1])
    else:
        url_train, url_valid = URL_MIND['small']
        url_test, test_zip = None, None

    train_zip = os.path.join(root_path, url_train.split("/")[-1])
    valid_zip = os.path.join(root_path, url_valid.split("/")[-1])

    if not os.path.exists(root_path):
        os.makedirs(root_path, exist_ok=True)
        for url, zip_path in zip([url_train, url_valid, url_test],
                                 [train_zip, valid_zip, test_zip]):
            if url is not None:
                download_dataset(url, zip_path)

    zip_files = [train_zip, valid_zip, test_zip]
    extract_mind_dataset(zip_files, root_path, mind)


def extract_mind_dataset(zip_file, mind_path, mind):
    train_zip, valid_zip, test_zip = zip_file

    if not os.path.exists(os.path.join(mind_path, 'train')):
        os.makedirs(os.path.join(mind_path, 'train'), exist_ok=True)
        extract_dataset(train_zip, os.path.join(mind_path, 'train'))

    if not os.path.exists(os.path.join(mind_path, 'dev')):
        os.makedirs(os.path.join(mind_path, 'dev'), exist_ok=True)
        extract_dataset(valid_zip, os.path.join(mind_path, 'dev'))

    if mind == 'large' and not os.path.exists(os.path.join(mind_path, 'test')):
        os.makedirs(os.path.join(mind_path, 'test'), exist_ok=True)
        extract_dataset(test_zip, os.path.join(mind_path, 'test'))


def process_mind_samples(mind_path):
    download = os.path.join(mind_path, 'download')
    train_behaviors, dev_behaviors = [], []

    with open(os.path.join(download, 'train', 'behaviors.tsv'), 'r', encoding='utf-8') as f:
        user_behaviors = f.readlines()  # 156965, 2232748

    for line in user_behaviors:
        imp, uid, timestamp, history, impressions = line.strip().split('\t')
        if timestamp.split()[0] == '11/14/2019':  # last day
            dev_behaviors.append(line)
        else:  # '11/09/2019' - '11/13/2019' 5 days
            train_behaviors.append(line)

    # ------ train data ------
    train_root = os.path.join(mind_path, 'train')  # MIND-small/train
    if not os.path.exists(train_root):
        os.makedirs(train_root, exist_ok=True)
        with open(os.path.join(train_root, 'behaviors.tsv'), 'w', encoding='utf-8') as f:
            for line in train_behaviors:  # 126695, 1801231
                f.write(line)
        src_news = os.path.join(download, 'train', 'news.tsv')
        shutil.copyfile(src_news, os.path.join(train_root, 'news.tsv'))

    # ------ dev data ------
    dev_root = os.path.join(mind_path, 'dev')  # MIND-small/dev
    if not os.path.exists(dev_root):
        os.makedirs(dev_root, exist_ok=True)
        with open(os.path.join(dev_root, 'behaviors.tsv'), 'w', encoding='utf-8') as f:
            for line in dev_behaviors:  # 30270, 431517
                f.write(line)
        src_news = os.path.join(download, 'train', 'news.tsv')
        shutil.copyfile(src_news, os.path.join(dev_root, 'news.tsv'))

    # ------ test data ------
    test_root = os.path.join(mind_path, 'test')  # MIND-small/test
    if not os.path.exists(test_root):
        os.makedirs(test_root, exist_ok=True)
        src_user = os.path.join(download, 'dev', 'behaviors.tsv')
        shutil.copyfile(src_user, os.path.join(test_root, 'behaviors.tsv'))
        src_news = os.path.join(download, 'dev', 'news.tsv')
        shutil.copyfile(src_news, os.path.join(test_root, 'news.tsv'))


def news_sample(sample_list, npratio):
    num_news = len(sample_list)

    if num_news >= npratio:
        sample_indices = np.random.choice(
            list(range(num_news)), size=npratio, replace=False)
    else:  # choose the same
        sample_indices = np.random.choice(
            list(range(num_news)), size=npratio, replace=True)

    result = [sample_list[k] for k in sample_indices]
    return result


def weight_initialize(param):
    if isinstance(param, nn.Linear):
        nn.init.xavier_uniform_(param.weight)
        if param.bias is not None:
            nn.init.constant_(param.bias, 0)

    # elif isinstance(param, nn.Embedding):
    #     nn.init.uniform_(param.weight, -0.1, 0.1)
    #     nn.init.zeros_(param.weight[0])


if __name__ == '__main__':
    prepare_mind_large()
