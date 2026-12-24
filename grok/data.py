"""模算术数据集：生成 (a, b, '=') -> c 的三元组，并按比例切分训练/验证集。"""
import torch

OPS = ("add", "sub", "mul", "div")


def _inverse_table(p):
    inv = torch.zeros(p, dtype=torch.long)
    for i in range(1, p):
        inv[i] = pow(i, -1, p)  # 模逆，i 与 p 互素（p 取素数）
    return inv


def build_pairs(p, op):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    if op == "add":
        c = (a + b) % p
    elif op == "sub":
        c = (a - b) % p
    elif op == "mul":
        c = (a * b) % p
    elif op == "div":
        keep = b != 0                      # 除数不能为 0
        a, b = a[keep], b[keep]
        c = (a * _inverse_table(p)[b]) % p
    else:
        raise ValueError(f"unknown op: {op}")
    return a, b, c


def make_dataset(p, op, train_frac, seed=0):
    """返回 (x_train, y_train), (x_val, y_val) 以及 p。

    x 的形状是 (N, 3)：[a, b, p]，其中 token p 代表 '=' 这一位置。
    """
    a, b, c = build_pairs(p, op)
    n = a.numel()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_train = int(round(n * train_frac))
    tr, va = perm[:n_train], perm[n_train:]
    x = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    return (x[tr], c[tr]), (x[va], c[va]), p
