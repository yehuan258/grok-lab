# Grokking 基线复现

极小的模算术 Transformer，用来复现「过拟合之后才泛化」的延迟泛化现象（Power et al. 2022 / Nanda et al. 2023），并产出可供分析的时间序列。

## 环境

虚拟环境在 `D:\grok\venv`（Python 3.11.9 + PyTorch 2.11 cu128），**不要**用系统默认的 `python`（那是别的东西自带的解释器）。

```powershell
$py = "D:\grok\venv\Scripts\python.exe"
```

## 跑一个基线

```powershell
cd C:\Users\yehua\Doubao\chats\2026-12-23\new-chat-1\grok-baseline
& $py train.py --op add --p 113 --train-frac 0.3 --steps 40000 `
  --out runs\add-p113-D30-s0 --tensorboard --ckpt-at 9000,12000,16000
```

实时看曲线（另开一个终端）：

```powershell
& $py -m tensorboard.main --logdir runs --port 6006
```

浏览器打开 http://localhost:6006 。跑完后出静态图：

```powershell
& $py plot.py runs\add-p113-D30-s0
```

## 产物

```
runs/add-p113-D30-s0/
├─ config.json     完整配置（含 torch 版本、设备），用于复现
├─ metrics.csv     step, train_loss/acc, val_loss/acc, ‖θ‖, lr, 已用秒数
├─ tb/             TensorBoard 事件
├─ ckpt_step9000.pt  检查点（默认 2–5 MB/个）
├─ summary.json    最终准确率、首次达到 0.5/0.9/0.99 的步数
└─ figures/curves.png
```

## 关键参数

| 参数 | 含义 | 默认 |
|---|---|---|
| `--op` | add / sub / mul / div mod p | add |
| `--p` | 模数（取素数） | 113 |
| `--train-frac` | 训练集占比，越小顿悟越晚 | 0.3 |
| `--layers / --d-model / --heads` | 层数 / 宽度 / 头数 | 1 / 128 / 4 |
| `--act` | relu / gelu | relu |
| `--ln` | 是否加 LayerNorm（深网络必须开） | 关 |
| `--lr / --wd` | 学习率 / 权重衰减（wd 是顿悟的必要条件） | 1e-3 / 1.0 |
| `--init-scale` | 初始化尺度，越大泛化越晚 | 1.0 |
| `--steps` | 总步数（全批量，一步 = 一个 epoch） | 40000 |

## 已知的坑

- **wd=0 不会顿悟**：权重衰减是这个现象的必要条件之一，跑之前先确认 `--wd` 不为 0。
- **学习率窗口窄**：大约一个数量级，离得太远要么立刻泛化、要么完全不泛化。
- **层数上去之后必须开 `--ln`**：不加 LayerNorm 的深层残差网络在 FP32 下容易数值爆炸。
- 全批量训练，`--steps` 就是 epoch 数；`metrics.csv` 里每 `--log-every` 步记一行。
