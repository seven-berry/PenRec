import os
import torch
from config import Config
from model import LLMoEModel, MoEGenModel
from iterator import MINDCorpus, TestIterator
from trainer import Trainer, Evaluation


class Executor:
    def __init__(self, args, corpus):
        self.args = args
        self.corpus = corpus
        self.batch_size = args.batch_size * 3 // 2

    def train(self):
        trainer = Trainer(self.args, self.corpus)
        trainer.train()
        save_file = 'model_' + str(trainer.best_dev_epoch) + '.pth'
        model_path = os.path.join(trainer.save_path, save_file)
        self.test(model_path)

    def test(self, model_path):
        torch.cuda.empty_cache()
        test_dataset = TestIterator(self.corpus, 'test')
        print('\nLoad test model from ' + str(model_path))

        model = MoEGenModel(self.args, self.corpus)
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.to(torch.device('cuda'))

        metric = Evaluation(self.batch_size)
        auc, mrr, ndcg5, ndcg10 = metric.eval(model, test_dataset)
        print('\nTest, auc: %.4f, mrr: %.4f, ndcg@5: %.4f, ndcg@10: %.4f\n'
              % (auc, mrr, ndcg5, ndcg10))

    def dev(self, model_path):
        torch.cuda.empty_cache()
        dev_dataset = TestIterator(self.corpus, 'dev')

        model = MoEGenModel(self.args, self.corpus)
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.to(torch.device('cuda'))

        metric = Evaluation(self.batch_size)
        auc, mrr, ndcg5, ndcg10 = metric.eval(model, dev_dataset)
        print('\nEval, auc: %.4f, mrr: %.4f, ndcg@5: %.4f, ndcg@10: %.4f\n'
              % (auc, mrr, ndcg5, ndcg10))


if __name__ == '__main__':
    print("\n****** configuration ******")
    config = Config()

    print("\n****** load mind corpus ******")
    mind_corpus = MINDCorpus(config)

    print("\n****** start training ******")
    Executor(config, mind_corpus).train()
