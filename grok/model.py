"""极小的 decoder-only Transformer，可调层数/宽度/头数/激活/是否 LayerNorm。

刻意把 W_Q/W_K/W_V/W_O/W_in/W_out 拆成独立线性层且不用 bias，
方便后面做注意力模式、傅里叶分量的机制分析。
"""
import math

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.W_K(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.W_V(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        att = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.W_O(y)


class MLP(nn.Module):
    def __init__(self, d_model, ratio, act):
        super().__init__()
        hidden = int(d_model * ratio)
        self.W_in = nn.Linear(d_model, hidden, bias=False)
        self.W_out = nn.Linear(hidden, d_model, bias=False)
        self.act = nn.ReLU() if act == "relu" else nn.GELU()

    def forward(self, x):
        return self.W_out(self.act(self.W_in(x)))


class Block(nn.Module):
    def __init__(self, d_model, n_heads, mlp_ratio, act, use_ln):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.mlp = MLP(d_model, mlp_ratio, act)
        self.ln1 = nn.LayerNorm(d_model) if use_ln else nn.Identity()
        self.ln2 = nn.LayerNorm(d_model) if use_ln else nn.Identity()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    """输入 [a, b, '=']，输出 p 维 logits，只在最后一个位置预测结果。"""

    def __init__(self, p, d_model=128, n_heads=4, n_layers=1, mlp_ratio=4.0,
                 act="relu", use_ln=False, init_scale=1.0, seq_len=3):
        super().__init__()
        self.p = p
        self.embed = nn.Embedding(p + 1, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, mlp_ratio, act, use_ln) for _ in range(n_layers)]
        )
        self.unembed = nn.Linear(d_model, p, bias=False)
        self.init_scale = init_scale
        self._reset_parameters()

    def _reset_parameters(self):
        s = self.init_scale
        nn.init.normal_(self.embed.weight, std=s)
        nn.init.normal_(self.pos.weight, std=s)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=s / math.sqrt(m.in_features))

    def forward(self, x):
        h = self.embed(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for blk in self.blocks:
            h = blk(h)
        return self.unembed(h[:, -1])
