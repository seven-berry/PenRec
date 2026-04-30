import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim, fc_dim, out_dim, dropout=0.2):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_dim, fc_dim)
        self.fc2 = nn.Linear(fc_dim, out_dim, bias=False)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        out = self.dropout(F.relu(self.fc1(x)))
        return F.relu(self.fc2(out))


class MoELayer(nn.Module):
    def __init__(self, in_dim, out_dim, moe_args, dropout=0.2):
        super(MoELayer, self).__init__()
        expert_num, expert_dim = moe_args

        self.gate = nn.Linear(in_dim, expert_num)
        self.experts = nn.ModuleList([MLP(
            in_dim, expert_dim, out_dim, dropout) for _ in range(expert_num)])

    def forward(self, x):
        gates = self.gate(x)  # (bt, num, 8)
        gates = F.softmax(gates, dim=-1)  # (bt, num, 1, 8)

        experts = [expert(x) for expert in self.experts]
        experts = torch.stack(experts, dim=-2)  # (bt, num, 8, emb)

        out = torch.matmul(gates.unsqueeze(dim=-2), experts)
        return out.squeeze(dim=-2), gates.sum(0)


class MixMoE(nn.Module):
    def __init__(self, in_dim, out_dim, moe_args, dropout=0.2):
        super(MixMoE, self).__init__()
        num_share_exps, num_spec_exps, exp_dim = moe_args
        num_exps = num_share_exps + num_spec_exps

        self.share_exps = nn.ModuleList([MLP(
            in_dim, exp_dim, out_dim, dropout) for _ in range(num_share_exps)])

        self.n_gate = nn.Linear(in_dim, num_exps)
        self.n_exps = nn.ModuleList([MLP(
            in_dim, exp_dim, out_dim, dropout) for _ in range(num_spec_exps)])

        self.u_gate = nn.Linear(in_dim, num_exps)
        self.u_exps = nn.ModuleList([MLP(
            in_dim, exp_dim, out_dim, dropout) for _ in range(num_spec_exps)])

    def forward(self, x, mode):
        if mode == 'news':
            gates = F.softmax(self.n_gate(x), dim=-1)
            sp_exps = torch.stack([net(x) for net in self.n_exps], dim=-2)
        else:  # 'user'
            gates = F.softmax(self.u_gate(x), dim=-1)
            sp_exps = torch.stack([net(x) for net in self.u_exps], dim=-2)

        sh_exps = torch.stack([net(x) for net in self.share_exps], dim=-2)
        exps = torch.cat([sh_exps, sp_exps], dim=-2)

        out = torch.matmul(gates.unsqueeze(dim=-2), exps)
        return out.squeeze(dim=-2), gates.sum(0)


# class AdaptNet(nn.Module):
#     def __init__(self, args, adapt_mode):
#         super().__init__()
#         self.mode = adapt_mode
#         self.gates = None
#
#         if self.mode == 'moe':
#             moe_args = [args.expert_num, args.expert_dim]
#             self.net = MoELayer(args.llm_vec_dim, args.llm_embed_dim, moe_args)
#         else:
#             self.net = MLP(args.llm_vec_dim, args.expert_dim, args.llm_embed_dim)
#
#     def forward(self, x):
#         if self.mode == 'moe':
#             llm_vec, self.gates = self.net(x)
#         else:
#             llm_vec = self.net(x)
#
#         return llm_vec, self.gates


class SelfAttention(nn.Module):
    def __init__(self, d_model, head_num, head_dim):
        super(SelfAttention, self).__init__()
        self.d_model = d_model  #
        self.head_num = head_num  # 20
        self.head_dim = head_dim  # 20
        self.attn_dim = self.head_num * self.head_dim  # 400
        self.scale_factor = math.sqrt(float(self.head_dim))

        self.WQ = nn.Linear(d_model, self.attn_dim)
        self.WK = nn.Linear(d_model, self.attn_dim)
        self.WV = nn.Linear(d_model, self.attn_dim)

    def forward(self, Q, K, V, mask=None):
        bs, seq = Q.size(0), Q.size(1)
        appear = [bs * self.head_num, seq, self.head_dim]

        Q = self.WQ(Q).view([bs, seq, self.head_num, self.head_dim])
        K = self.WK(K).view([bs, seq, self.head_num, self.head_dim])
        V = self.WV(V).view([bs, seq, self.head_num, self.head_dim])

        Q = Q.permute(0, 2, 1, 3).contiguous().view(appear)  # (bt*h, len_q, d_k)
        K = K.permute(0, 2, 1, 3).contiguous().view(appear)  # (bt*h, len_k, d_k)
        V = V.permute(0, 2, 1, 3).contiguous().view(appear)  # (bt*h, len_k, d_v)

        A = torch.bmm(Q, K.permute(0, 2, 1)) / self.scale_factor
        if mask is not None:  # (bs, len_k)
            _mask = mask.repeat([1, self.head_num])
            _mask = _mask.view([bs * self.head_num, 1, seq]).repeat([1, seq, 1])
            alpha = F.softmax(A.masked_fill(_mask == 0, -1e9), dim=2)
        else:  # without mask
            alpha = F.softmax(A, dim=2)  # (bt*h, len_q, len_k)

        out = torch.bmm(alpha, V).view([bs, self.head_num, seq, self.head_dim])
        out = out.permute([0, 2, 1, 3]).contiguous().view([bs, seq, self.attn_dim])
        return out  # (bt, len_q, h*d_v)


class AttnLayer(nn.Module):
    def __init__(self, in_dim: int, attn_dim: int):
        super(AttnLayer, self).__init__()
        self.fc1 = nn.Linear(in_dim, attn_dim, bias=True)
        self.fc2 = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, x, mask=None):
        attn = torch.tanh(self.fc1(x))
        attn = self.fc2(attn).squeeze(dim=2)  # (bs, seq)

        if mask is not None:
            alpha = F.softmax(attn.masked_fill(mask == 0, -1e9), dim=1)
        else:  # (bt, 1, seq)
            alpha = F.softmax(attn, dim=1)

        out = torch.bmm(alpha.unsqueeze(dim=1), x).squeeze(dim=1)  # (bt, dim)
        return out
