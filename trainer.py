import os
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import numpy as np
from model import LLMoEModel, MoEGenModel
from iterator import TrainIterator, TestIterator
from utils import weight_initialize

folder = os.path.dirname(__file__)
model_root = os.path.join(os.path.dirname(folder), 'checkpoint')  # /data


class Trainer:
    def __init__(self, args, corpus):
        self.save_path = self._init_args(args)
        self.metric = Evaluation(self.batch_size * 3 // 2)

        self.train_dataset = TrainIterator(corpus)
        self.dev_dataset = TestIterator(corpus, 'dev')

        self.model = MoEGenModel(args, corpus)
        self.model.apply(weight_initialize).cuda()

        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()), lr=args.lr)

    def _init_args(self, args):
        self.mind_type = args.mind_type
        self.batch_size = args.batch_size
        self.epochs = args.epochs
        self.early_stop_epoch = args.early_stop_epoch

        self.best_dev_epoch = 0
        self.epoch_not_increase = 0
        self.best_dev_avg = AvgMetric(0., 0., 0., 0.)

        timestamp = int(time.time())
        save_path = os.path.join(model_root, self.mind_type, str(timestamp))
        os.makedirs(save_path, exist_ok=True)
        print('create model save dir ' + str(save_path) + '\n')
        return save_path

    def train(self):
        # --- eval before train ---
        # auc, mrr, ndcg5, ndcg10 = self.metric.eval(self.model, self.dev_dataset)
        # print('Evaluation, auc: %.4f, mrr: %.4f, ndcg@5: %.4f, ndcg@10: %.4f\n'
        #       % (auc, mrr, ndcg5, ndcg10))

        # --- begin training ---
        for epoch in tqdm(range(1, self.epochs + 1)):
            print('\n--- Begin epoch ' + str(epoch) + '---')
            self.train_dataset.train_negative_samples()
            trn_loader = DataLoader(
                self.train_dataset, batch_size=self.batch_size, shuffle=True)

            start = time.time()
            self.model.train()  # set self.training = True
            epoch_loss, step = 0, 0
            tqdm_util = tqdm(trn_loader, position=0)

            for batch in tqdm_util:
                loss = self.model.cal_loss(batch)
                epoch_loss += float(loss)
                tqdm_util.set_postfix({'step loss': '{0:.4f}'.format(loss)})
                step += 1
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            train_time = time.time() - start
            print('Epoch %d : train loss: %.4f, train time: %.4f' % (
                epoch, epoch_loss / step, train_time))

            # Evaluation
            auc, mrr, ndcg5, ndcg10 = self._eval_and_save(epoch)
            print('Evaluation, auc: %.4f, mrr: %.4f, ndcg@5: %.4f, ndcg@10: %.4f\n'
                  % (auc, mrr, ndcg5, ndcg10))

    def _eval_and_save(self, epoch):
        auc, mrr, ndcg5, ndcg10 = self.metric.eval(self.model, self.dev_dataset)
        avg = AvgMetric(auc, mrr, ndcg5, ndcg10)

        if avg > self.best_dev_avg:
            self.best_dev_avg = avg
            self.best_dev_epoch = epoch
            save_file = os.path.join(self.save_path, 'model_' + str(epoch) + '.pth')
            torch.save(self.model.state_dict(), save_file)
            print('Model has saved in %s\n' % str(save_file))

        return auc, mrr, ndcg5, ndcg10


class Evaluation(object):
    def __init__(self, batch_size):
        self.batch_size = batch_size

    def eval(self, model, dataset):
        torch.cuda.empty_cache()
        imps, scores, labels = [], [], []
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        start = time.time()
        model.eval()  # set self.training = False
        with torch.no_grad():
            for batch in tqdm(loader, position=0):
                imp, label = batch[-2:]
                logits = model.predict(batch[:-2])  # (bt, 1)
                logits = logits.squeeze(dim=-1)
                imps.extend(imp.tolist())
                labels.extend(label.tolist())
                scores.extend(logits.detach().cpu().tolist())
        eval_time = time.time() - start
        print('eval time: %.4f' % eval_time)

        scores, labels = self._group_impressions(imps, scores, labels)
        auc, mrr, ndcg_5, ndcg_10 = self.compute_metrics(labels, scores)
        return auc, mrr, ndcg_5, ndcg_10

    @staticmethod
    def _group_impressions(imps, scores, labels):
        num_imps = imps[-1] + 1  # 73152
        imp_scores = [[] for _ in range(num_imps)]
        imp_labels = [[] for _ in range(num_imps)]
        for imp, score, label in zip(imps, scores, labels):
            imp_scores[imp].append(score)
            imp_labels[imp].append(label)

        scores = [x for x in imp_scores if x != []]
        labels = [x for x in imp_labels if x != []]
        return scores, labels

    def compute_metrics(self, labels, scores):
        auc = [roc_auc_score(each_labels, each_preds)
               for each_labels, each_preds in zip(labels, scores)]
        group_auc = float(np.mean(auc))

        mrr = [self.mrr_score(each_labels, each_preds)
               for each_labels, each_preds in zip(labels, scores)]
        mean_mrr = float(np.mean(mrr))

        ndcg_5 = [self.ndcg_score(each_labels, each_preds, 5)
                  for each_labels, each_preds in zip(labels, scores)]
        mean_ndcg_5 = float(np.mean(ndcg_5))

        ndcg_10 = [self.ndcg_score(each_labels, each_preds, 10)
                   for each_labels, each_preds in zip(labels, scores)]
        mean_ndcg_10 = float(np.mean(ndcg_10))

        return group_auc, mean_mrr, mean_ndcg_5, mean_ndcg_10

    @staticmethod
    def dcg_score(y_true, y_score, k=10):
        order = np.argsort(y_score)[::-1]
        y_true = np.take(y_true, order[:k])
        gains = 2 ** y_true - 1
        discounts = np.log2(np.arange(len(y_true)) + 2)
        return np.sum(gains / discounts)

    def ndcg_score(self, y_true, y_score, k=10):
        best = self.dcg_score(y_true, y_true, k)
        actual = self.dcg_score(y_true, y_score, k)
        return actual / best

    @staticmethod
    def mrr_score(y_true, y_score):
        order = np.argsort(y_score)[::-1]  # idx
        y_true = np.take(y_true, order)
        rr_score = y_true / (np.arange(len(y_true)) + 1)
        return np.sum(rr_score) / np.sum(y_true)

    @staticmethod
    def ctr_score(y_true, y_score, k=1):
        order = np.argsort(y_score)[::-1]
        y_true = np.take(y_true, order[:k])
        return np.mean(y_true)


class AvgMetric:
    def __init__(self, auc, mrr, ndcg5, ndcg10):
        self.auc = auc
        self.mrr = mrr
        self.ndcg5 = ndcg5
        self.ndcg10 = ndcg10
        self.avg = (self.auc + self.mrr + (self.ndcg5 + self.ndcg10) / 2) / 3

    def __gt__(self, value):
        return self.avg > value.avg

    def __ge__(self, value):
        return self.avg >= value.avg

    def __lt__(self, value):
        return self.avg < value.avg

    def __le__(self, value):
        return self.avg <= value.avg

    def __str__(self):
        return '%.4f\tAUC = %.4f\tMRR = %.4f\tnDCG@5 = %.4f\tnDCG@10 = %.4f' % (
            self.avg, self.auc, self.mrr, self.ndcg5, self.ndcg10)
