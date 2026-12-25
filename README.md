# grok-lab —— 把实验纪律编译成代码的极小工具集

极小的模算术 Transformer（复现 grokking：过拟合之后才泛化，Power 2022 / Nanda 2023），
外面套一层"六个命令 + 一套目录约定 + 一份强制假设文件"的纪律层。

**执行者可以是人也可以是 AI，纪律不靠自觉，靠返回值。**
完整接口见 [`CONTRACT.md`](CONTRACT.md)，能力边界与融合矩阵见 [`kb/TOOLS.md`](kb/TOOLS.md)。

## 环境

虚拟环境在 `D:\grok\venv`（Python 3.11.9 + PyTorch 2.11 cu128）。
**不要**用 PATH 上的 `python`（那是另一个运行时自带解释器，装不了 torch）。

```powershell
$py = "D:\grok\venv\Scripts\python.exe"
```

## 六个命令速查

所有命令的最后一行都是统一 JSON 信封（`{ok, command, run_id, artifacts, result, error}`），
同时追加到 `runs/<run_id>/command_log.jsonl`；失败用 §3.0 的错误码表。

```powershell
# 1) run —— 跑一次训练（第 0 步校验假设，缺 Claim 直接拒绝）
& $py train.py --hypothesis H001 --steps 40000 --log-every 100 --tensorboard

# 只想看"将要用什么参数、大概跑多久"，不真跑
& $py train.py --hypothesis H001 --steps 40000 --dry-run

# 2) plot —— 一个 run 出图（--list 看可用列，--dry-run 看将画什么）
& $py plot.py runs\<run_id> --xlog --smooth 50

# 3) sweep —— 扫参数（展开即冻结配置，再逐个调 run）
& $py sweep.py --hypothesis H001 --grid wd=0.1,1.0,3.0 --seeds 0,1 --steps 40000

# 4) ls —— 看全部 run（broken = 假设指纹对不上）
& $py ls.py
& $py ls.py --status broken

# 5) fit —— 把曲线变成数字（logistic 出 t_mid，segmented 出拐点）
& $py fit.py runs\<run_id> --series val_acc --form logistic

# 6) compare —— 多 run 叠一张图（--align t_mid 做归一化坍缩）
& $py compare.py runs\A runs\B --metrics val_acc,val_loss --xlog
```

实时看曲线：`& $py -m tensorboard.main --logdir runs --port 6006`（浏览器开 http://localhost:6006）。

## 产物

```
runs/<run_id>/                     run_id = <日期>_<op>-p<p>-D<pct>-s<seed>[-<tag>]
├─ config.json      完整解析后的配置 + 假设指纹(sha256) + 环境 + git commit
├─ overrides.txt    原始命令行，原样一行
├─ metrics.csv      step, train_loss, train_acc, val_loss, val_acc, wnorm, lr, elapsed_s
├─ summary.json     t_grok、首达 0.5/0.9/0.99 的步数、终值、墙钟
├─ command_log.jsonl  每次调用的信封
├─ ckpt_step*.pt     检查点（--ckpt-at）
├─ tb/              TensorBoard 事件
├─ analysis/*.json  fit 产出的拟合结果（含 pipeline，可重算）
└─ figures/*.png    plot / fit 出的图（重名自动加时间后缀，不覆盖）

exports/
├─ <日期>_sweep-<tag>.csv        sweep 汇总表
├─ <日期>_compare_<tag>.csv      compare 汇总表
├─ <日期>_sweep-<tag>/configs/   R2 冻结的完整配置
└─ figures/compare_<tag>.png
```

`runs/`、`sandbox/`、`exports/` 都在 `.gitignore` 里：**代码进版本库，产物留本地。**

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
| `--steps` | 总步数（全批量，一步 = 一次参数更新） | 40000 |

## 已知的坑（都是实测踩过的）

- **wd=0 不会顿悟**：权重衰减是必要条件，跑之前先确认 `--wd` 不为 0。
- **学习率窗口窄**：大约一个数量级，离太远要么立刻泛化、要么完全不泛化。
- **层数上去必须开 `--ln`**：不加 LayerNorm 的深层残差网络在 FP32 下容易数值爆炸。
- **wd=3.0 在 30000 步内不顿悟**（本机实测：val_acc 0.028，train_acc 100%）。别以为"正则越强顿悟越快"。
- **`sweep` 跑短任务不划算**：每个子任务要重新 import torch，约 8 s 启动开销会盖过训练本身。
- 全批量训练，`--steps` 就是 epoch 数；`metrics.csv` 每 `--log-every` 步记一行。

## 基线结果（本机 RTX 4060 Laptop）

`add mod 113`、D=30%、1 层 d=128 4 头、lr 1e-3、wd 1.0、40000 步：

- 训练集 300 步到 100%，验证集 22900 步才 10%，**28300 步到 90%**，29000 步到 99%
- 终值 val acc 0.9985 / val loss 0.0067，墙钟 255 s（约 170 it/s，226,048 参数）
- `fit --series val_acc --form logistic`：t_mid = 27169 ± 64，R² = 0.992
