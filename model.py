import os
from abc import abstractmethod
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import SelfAttention, AttnLayer, MixMoE, MoELayer


class BaseNewsEncoder(nn.Module):
    def __init__(self, args, corpus):
        super().__init__()
        mhsa_dim = args.head_num * args.head_dim
        self.dropout = nn.Dropout(p=args.dropout_rate, inplace=True)

        word_vecs = np.load(os.path.join(corpus.root, "word_embed_matrix.npy"))
        self.word_embed_matrix = nn.Embedding.from_pretrained(
            torch.from_numpy(word_vecs), freeze=False, padding_idx=0)  # (31110, 300)

        self.mhsa = SelfAttention(args.word_embed_dim, args.head_num, args.head_dim)
        self.pool = AttnLayer(mhsa_dim, args.attn_dim)

    def forward(self, inputs, mask=None):
        bs, num, seq = inputs.size()
        inputs = inputs.reshape(bs * num, seq)
        if mask is not None:
            mask = mask.view([bs * num, -1])

        w = self.dropout(self.word_embed_matrix(inputs))
        c = self.dropout(self.mhsa(w, w, w, mask))
        news_vec = self.pool(c, mask=mask).view([bs, num, -1])
        return news_vec


class BaseUserEncoder(nn.Module):
    def __init__(self, args, news_encoder):
        super().__init__()
        self.news_encoder = news_encoder
        mhsa_dim = args.head_num * args.head_dim
        self.dropout = nn.Dropout(p=args.dropout_rate, inplace=True)

        news_dim = args.news_embed_dim
        self.mhsa = SelfAttention(news_dim, args.head_num, args.head_dim)
        self.pool = AttnLayer(mhsa_dim, args.attn_dim)

    def forward(self, inputs, mask=None):
        n = self.news_encoder(inputs[0], inputs[1])
        c = self.dropout(self.mhsa(n, n, n, mask))
        user_vec = self.pool(c, mask=mask)
        return user_vec


class BaseModel(nn.Module):
    def __init__(self):
        super(BaseModel, self).__init__()
        self.loss = self.negative_log_softmax

    @staticmethod
    def negative_log_softmax(logits):  # (bt, 5)
        loss = (-torch.log_softmax(logits, dim=1).select(dim=1, index=0)).mean()
        return loss

    @staticmethod
    def negative_log_sigmoid(logits):
        positive_sigmoid = torch.clamp(torch.sigmoid(logits[:, 0]), min=1e-15, max=1)
        negative_sigmoid = torch.clamp(torch.sigmoid(-logits[:, 1:]), min=1e-15, max=1)
        loss = -(torch.log(positive_sigmoid).sum() + torch.log(negative_sigmoid).sum()) / logits.numel()
        return loss

    @staticmethod
    def process_inputs(batch_data):
        uix, click_data, candi_data = batch_data

        for i in range(len(click_data)):
            click_data[i] = click_data[i].to('cuda')
        for i in range(len(candi_data)):
            candi_data[i] = candi_data[i].to('cuda')

        uix = uix.to('cuda')  # (bt,)
        return uix, click_data, candi_data

    def mode_fusion(self, vecs, mode):
        ins = torch.concat(vecs, dim=-1)
        out = self.news_fusion(ins) if mode == 'news' else self.user_fusion(ins)
        return out

    @abstractmethod
    def forward(self, inputs):
        pass

    @abstractmethod
    def cal_loss(self, inputs):
        pass

    @abstractmethod
    def predict(self, inputs):
        pass

    def cal_moe_loss(self, gates):
        gate_loss = [torch.std(gate) for gate in gates]
        return self.alpha * sum(gate_loss)


class LLMoEModel(BaseModel):
    def __init__(self, args, corpus):
        super(LLMoEModel, self).__init__()
        self.news_encoder = BaseNewsEncoder(args, corpus)
        self.user_encoder = BaseUserEncoder(args, self.news_encoder)
        self.__init_weight(args, corpus.root)
        self.alpha = args.alpha

    def __init_weight(self, args, root):
        ln_emb = np.load(os.path.join(root, "news_llm_matrix.npy"))
        lu_emb = np.load(os.path.join(root, "user_llm_matrix.npy"))

        self.lu_embeds = nn.Embedding.from_pretrained(
            torch.from_numpy(lu_emb), freeze=True, padding_idx=0)
        self.ln_embeds = nn.Embedding.from_pretrained(
            torch.from_numpy(ln_emb), freeze=True, padding_idx=0)

        self.adaptor = MixMoE(
            in_dim=args.llm_vec_dim, out_dim=args.news_embed_dim,
            moe_args=[args.exp_share_num, args.exp_specif_num, args.expert_llm_dim]
        )
        self.news_fusion, self.user_fusion = (
            nn.Linear(args.news_embed_dim + args.news_embed_dim,
                      args.news_embed_dim) for _ in range(2)
        )

    def _news_llm_encoder(self, nix):
        n_embed = F.normalize(self.ln_embeds(nix), dim=-1)
        n_embed, gates = self.adaptor(n_embed, 'news')
        return n_embed, gates.sum(0)

    def _user_llm_encoder(self, uix):
        u_embed = F.normalize(self.lu_embeds(uix), dim=-1)
        u_embed, gates = self.adaptor(u_embed, 'user')
        return u_embed, gates

    def forward(self, inputs):
        uix, click_data, candi_data = self.process_inputs(inputs)
        click_index, click_mask, click_title, click_title_mask = click_data
        nix, candi_title, candi_title_mask = candi_data

        ln_vec, n_gates = self._news_llm_encoder(nix)
        lu_vec, u_gates = self._user_llm_encoder(uix)

        n_vec = self.news_encoder(candi_title, candi_title_mask)
        u_vec = self.user_encoder([click_title, click_title_mask], click_mask)

        news_vec = self.mode_fusion([n_vec, ln_vec], 'news')
        user_vec = self.mode_fusion([u_vec, lu_vec], 'user')

        user_vec = user_vec.unsqueeze(dim=1).repeat(1, news_vec.size(1), 1)
        logits = (user_vec * news_vec).sum(dim=-1)  # (bt, 5)
        return logits, [n_gates, u_gates]

    def predict(self, inputs):
        logits, _ = self.forward(inputs)
        return logits

    def cal_loss(self, inputs):
        logits, gates = self.forward(inputs)
        loss = self.loss(logits) + self.cal_moe_loss(gates)
        return loss


class MoeNewsEncoder(nn.Module):
    def __init__(self, args, corpus):
        super(MoeNewsEncoder, self).__init__()
        self.mhsa_dim = args.head_num * args.head_dim

        word_vecs = np.load(os.path.join(corpus.root, "word_embed_matrix.npy"))
        self.word_embed_matrix = nn.Embedding.from_pretrained(
            torch.from_numpy(word_vecs), freeze=False, padding_idx=0)  # (31110, 300)

        self.mhsa = SelfAttention(args.word_embed_dim, args.head_num, args.head_dim)
        self.pool = AttnLayer(self.mhsa_dim, args.attn_dim)
        self.dropout = nn.Dropout(p=args.dropout_rate, inplace=True)

        self.layer_norm_1 = nn.LayerNorm(args.word_embed_dim)
        self.layer_norm_2 = nn.LayerNorm(self.mhsa_dim)
        self.moe_layer = MoELayer(
            self.mhsa_dim, self.mhsa_dim, [args.expert_num, args.expert_dim])

    def forward(self, inputs, mask=None):
        bs, num, seq = inputs.size()
        inputs = inputs.reshape(bs * num, seq)
        if mask is not None:
            mask = mask.view([bs * num, -1])

        wx = self.layer_norm_1(self.dropout(self.word_embed_matrix(inputs)))
        cx = self.layer_norm_2(self.mhsa(wx, wx, wx, mask))
        cx, gates = self.moe_layer(self.dropout(cx))
        news_vec = self.pool(cx, mask=mask).view([bs, num, -1])
        return news_vec, gates.sum(0)


class MoeUserEncoder(nn.Module):
    def __init__(self, args, news_encoder):
        super(MoeUserEncoder, self).__init__()
        self.news_encoder = news_encoder
        self.mhsa_dim = self.news_encoder.mhsa_dim

        self.mhsa = SelfAttention(self.mhsa_dim, args.head_num, args.head_dim)
        self.pool = AttnLayer(self.mhsa_dim, args.attn_dim)
        self.dropout = nn.Dropout(p=args.dropout_rate, inplace=True)

        self.layer_norm_1 = nn.LayerNorm(self.mhsa_dim)
        self.layer_norm_2 = nn.LayerNorm(self.mhsa_dim)
        self.moe_layer = MoELayer(
            self.mhsa_dim, self.mhsa_dim, [args.expert_num, args.expert_dim])

    def forward(self, inputs, mask=None):
        nx, n_gates = self.news_encoder(inputs[0], inputs[1])
        nx = self.layer_norm_1(self.dropout(nx))
        cx = self.layer_norm_2(self.mhsa(nx, nx, nx, mask))
        cx, gates = self.moe_layer(self.dropout(cx))
        user_vec = self.pool(cx, mask=mask)
        return user_vec, n_gates, gates


class MoEGenModel(BaseModel):
    def __init__(self, args, corpus):
        super(MoEGenModel, self).__init__()
        self.news_encoder = MoeNewsEncoder(args, corpus)
        self.user_encoder = MoeUserEncoder(args, self.news_encoder)
        self.alpha = args.alpha

    def forward(self, inputs):
        uix, click_data, candi_data = self.process_inputs(inputs)
        click_index, click_mask, click_title, click_title_mask = click_data
        nix, candi_title, candi_title_mask = candi_data

        news_vec = self.news_encoder(candi_title, candi_title_mask)
        user_vec = self.user_encoder([click_title, click_title_mask], click_mask)

        user_vec = user_vec.unsqueeze(dim=1).repeat(1, news_vec.size(1), 1)
        logits = (user_vec * news_vec).sum(dim=-1)  # (bt, 5)
        return logits

    def cal_loss(self, inputs):
        logits, gates = self.forward(inputs)
        return self.loss(logits) + self.cal_moe_loss(gates)

    def predict(self, inputs):
        logits = self.forward(inputs)
        return logits


class CombineModel(BaseModel):
    def __init__(self, args, corpus):
        super(CombineModel, self).__init__()
        self.news_encoder = MoeNewsEncoder(args, corpus)
        self.user_encoder = MoeUserEncoder(args, self.news_encoder)

        self._init_llm_weight(args, corpus.root)
        self.news_embed_dim = self.news_encoder.mhsa_dim

        self.news_fusion, self.user_fusion = (
            nn.Linear(self.news_embed_dim * 2, self.mhsa_dim) for _ in range(2)
        )

    def _init_llm_weight(self, args, root):
        ln_emb = np.load(os.path.join(root, "news_llm_matrix.npy"))
        lu_emb = np.load(os.path.join(root, "user_llm_matrix.npy"))

        self.lu_embeds = nn.Embedding.from_pretrained(
            torch.from_numpy(lu_emb), freeze=True, padding_idx=0)
        self.ln_embeds = nn.Embedding.from_pretrained(
            torch.from_numpy(ln_emb), freeze=True, padding_idx=0)

        self.adaptor = MixMoE(
            in_dim=args.llm_vec_dim, out_dim=self.mhsa_dim,
            moe_args=[args.exp_share_num, args.exp_specif_num, args.expert_dim]
        )

    def _news_llm_encoder(self, nix):
        n_embed = F.normalize(self.ln_embeds(nix), dim=-1)
        n_embed, gates = self.adaptor(n_embed, 'news')
        return n_embed, gates.sum(0)

    def _user_llm_encoder(self, uix):
        u_embed = F.normalize(self.lu_embeds(uix), dim=-1)
        u_embed, gates = self.adaptor(u_embed, 'user')
        return u_embed, gates

    def forward(self, inputs):
        uix, click_data, candi_data = self.process_inputs(inputs)
        click_index, click_mask, click_title, click_title_mask = click_data
        nix, candi_title, candi_title_mask = candi_data

        n_vec = self.news_encoder(candi_title, candi_title_mask)
        u_vec = self.user_encoder([click_title, click_title_mask], click_mask)

        ln_vec, ln_gates = self._news_llm_encoder(nix)
        lu_vec, lu_gates = self._user_llm_encoder(uix)

        news_vec = self.mode_fusion([n_vec, ln_vec], 'news')
        user_vec = self.mode_fusion([u_vec, lu_vec], 'user')
        user_vec = user_vec.unsqueeze(dim=1).repeat(1, news_vec.size(1), 1)

        logits = (user_vec * news_vec).sum(dim=-1)  # (bt, 5)
        return logits, [ln_gates, lu_gates]

    def cal_loss(self, inputs):
        logits, gates = self.forward(inputs)
        loss = self.loss(logits) + self.cal_moe_loss(gates)
        return loss

    def cal_moe_loss(self, gates):
        gate_loss = [torch.std(gate) for gate in gates]
        return self.alpha * sum(gate_loss)

    def predict(self, inputs):
        logits = self.forward(inputs)
        return logits
