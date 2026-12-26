# CONTRACT —— 实验工具的约定

**版本 0.5.0** ｜ 契约版本与工具版本同号，改本文件必须升版本号。

> 这份文件是唯一的接口说明书。工具、AI、以及三个月后的你，都按它说话。
> 只要遵守它，任何新工具都能自动接上；不遵守它，再好的工具也是孤岛。

---

## 0. 定位

把实验纪律编译成代码的极小工具集：**六个命令、一套目录约定、一份强制填写的假设文件**。

- 执行者可以是人，也可以是 AI；**纪律不靠自觉，靠返回值。**
- 工具不生产科学，只保证"跑过的每一步都能被追溯、被质疑、被重跑"。
- 内核稳定（预设分析走命令），边缘自由（临时分析读命令吐出的 JSON 自己算，但必须落盘）。

---

## 1. 目录契约

```
<repo>\
├─ CONTRACT.md                 本文件
├─ kit.py                      公共层：信封 / 假设校验 / run_id / 绘图风格（不是命令）
├─ grok\                       数据集与模型（可复用库）
│  ├─ data.py
│  └─ model.py
├─ train.py                    命令 run
├─ plot.py                     命令 plot
├─ sweep.py                    命令 sweep
├─ ls.py                       命令 ls
├─ fit.py                      命令 fit
├─ compare.py                  命令 compare
├─ kb\                         知识库：都是 markdown，进 git
│  ├─ TOOLS.md                 能力边界与融合矩阵（人读）
│  └─ hypotheses\
│     ├─ _template.md
│     └─ H001-*.md
├─ sandbox\                    自由探索区：不受纪律约束，不进 git
├─ runs\                       全部运行产物，不进 git
│  └─ <run_id>\
├─ exports\                    跨 run 的汇总产物
└─ requirements.txt
```

**职责划分**：`kb\` 存意图（人写），`runs\` 存事实（工具写），`sandbox\` 存草稿（随便写）。
三者用 `run_id` 互相引用。

### run_id 规则

```
<YYYY-MM-DD>_<op>-p<p>-D<pct>-s<seed>[-<tag>]
例：2026-12-25_add-p113-D30-s0
```

- 全局唯一；目录已存在 → 拒绝执行（错误码 `run_exists`），**永不覆盖**。
- 新增维度（如层数）加在 tag 位：`2026-12-25_add-p113-D30-s0-L2`。

---

## 2. 产物规格

### 2.1 `runs/<run_id>/`

| 文件 | 谁写 | 内容 |
|---|---|---|
| `config.json` | run | **完整解析后**的配置 + 环境 + 假设指纹 |
| `overrides.txt` | run | 原始命令行（原样一行） |
| `metrics.csv` | run | 逐步指标，列固定（见下） |
| `summary.json` | run | 终值 + 顿悟步数 + 关联的假设 |
| `analysis/<series>__<form>.json` | fit | 一次拟合的全部信息 |
| `figures/*.png` | plot/fit/compare | 图 |
| `ckpt_step*.pt` | run | 检查点（按 `--ckpt-at` 指定） |
| `tb/` | run | TensorBoard 事件（可选） |
| `command_log.jsonl` | 各命令 | 每次调用追加一行信封（R4 的"同时落盘"落点；跨 run 的写进 `exports/command_log.jsonl`） |

`metrics.csv` 列（顺序固定，后续只许在末尾追加）：

```
step, train_loss, train_acc, val_loss, val_acc, wnorm, lr, elapsed_s
```

`config.json` 的必含字段：

```json
{
  "run_id": "...",
  "hypothesis": {"id": "H001", "sha256": "<假设文件内容的哈希>"},
  "params": { "...全部训练参数，解析后的最终值..." },
  "env": {"python": "3.11.9", "torch": "2.11.0+cu128",
          "device": "cuda", "gpu": "...", "git_commit": "a1b2c3d 或 null"}
}
```

> 存假设文件的 **sha256** 是为了防事后改判定标准：改了假设，指纹就对不上，`ls` 会标出来。

### 2.2 `kb/hypotheses/H###.md`

文件头（frontmatter）**只有两个必填字段**，其余自由：

```markdown
---
id: H001
status: PROPOSED        # PROPOSED | RUNNING | SUPPORTED | REFUTED | CLOSED
created: 2026-12-25
---

## Claim
（一句话：我想验证什么。必填，缺了不许跑。）

## 判定标准
（什么结果算支持、什么算推翻。必填，缺了不许跑。跑前写死，跑后不许改。）

## 计划
（要跑哪些 run、几个种子。）

## Caveats
（已知的薄弱处。）
```

- `status` 由人改，工具只读。
- 结论不写在这里，写在 `kb/findings/`（v0.2 再开，先允许写在 Caveats 下面）。

### 2.3 `sandbox/`

不受任何规则约束的目录。允许烂尾、允许没有结论、允许随手写脚本。
**唯一要求**：如果某个草稿最后变成了正式实验，把它"提升"为一份假设文件 + 一个 run，而不是把 sandbox 里的东西直接当结论引用。

---

## 3. 命令契约

### 3.0 统一输出信封（所有命令都必须遵守）

人类可读的内容打 stdout；**最后一行必须是**一行 JSON，且同时落盘：

```json
{"ok": true, "command": "fit", "run_id": "...",
 "artifacts": ["runs/.../analysis/test_loss__logistic.json"],
 "result": { ... }, "error": null}
```

失败时：

```json
{"ok": false, "command": "run", "error": "missing_claim",
 "hint": "kb/hypotheses/H001.md 缺少 Claim 字段", "artifacts": []}
```

**错误码表**（新命令只能从这里选，或在本表里登记新码）：

| 码 | 含义 |
|---|---|
| `missing_claim` | 假设文件不存在，或缺 Claim / 判定标准 |
| `bad_hypothesis_link` | config 里的 hypothesis_id 指向不存在的文件 |
| `run_exists` | 目标目录已存在 |
| `no_metrics` | run 目录里没有 metrics.csv |
| `unknown_series` | 指定的指标列不存在 |
| `range_empty` | 选定的步数区间内没有数据 |
| `fit_no_converge` | 拟合未收敛 |
| `not_implemented` | 命令存在但该选项未实现 |
| `bad_usage` | 命令行参数本身不合法（拼错、越界、互斥冲突）——argparse 层就要吐信封 |

这条信封是"工具融合"的技术前提：**下游只读 JSON，不读 CSV、不读图。**

### 3.1 `run` —— 跑一次训练

| | |
|---|---|
| 输入 | `--hypothesis H001` + 全部训练参数 + `--run-id`（可选，缺省自动生成）+ `--from-config`（消费 sweep 冻结的配置）+ `--tag` + `--dry-run` |
| 产物 | `runs/<run_id>/` 全套 |
| JSON | `run_dir`, `summary{t_grok, final_val_acc, wall_time_s, batch_size, samples_per_step, epochs_total}`, `artifacts[]`, `params_defaulted[]` |

**第 0 步必须是假设校验**（见 §4 R1）。`--from-config` 时冻结值优先于命令行，冲突项写进 `params_overridden`。

**`--batch-size`（v0.4.0 新增）**：`0`（默认）= 全批量，1 step = 1 epoch，与 v0.3 行为逐位一致；
`>0 且 < 训练集` = 每步有放回采样这么多样本，采样器种子由 `seed*7919+13` 派生；
`>= 训练集` = 按全批量处理并打印提示；**负数 → `bad_usage`，且必须在 `mkdir` 之前拒绝**
（否则会留下空 run 目录）。
注意步的语义随之改变：判定 `t_grok` / `R` 时横轴必须是 `epochs_total`，不是 step。

**`--split-seed`（v0.5.0 新增）**：数据划分用的种子。`-1`（默认）= 跟随 `--seed`，即旧行为，
逐位一致；`>=0` = 与初始化分离，报告方差时才能把"换了个划分"和"换了个初始化"分开。
summary 里 `split_seed_effective` 记录实际生效值。`< -1` → `bad_usage`，同样在建目录前拒绝。

### 3.2 `plot` —— 一个 run 出图

| | |
|---|---|
| 输入 | `<run_dir>` `--xlog` `--smooth N` `--metrics train_acc,val_acc` `--tag local` |
| 产物 | `runs/<run_id>/figures/<tag>.png` |
| JSON | `figure`, `series_used[]`, `grok_step` |

### 3.3 `sweep` —— 一个参数扫多个值

| | |
|---|---|
| 输入 | `--hypothesis H001` `--grid wd=0.1,1.0,3.0` `--seeds 0,1,2` + 基础参数 |
| 产物 | N 个 `runs/<run_id>/` + `exports/<date>_sweep-<tag>.csv` |
| JSON | `runs[]`, `table`, `n_jobs` |

网格在**展开时**就把每个组合解析成完整 config 并固化（见 §4 R2），随后逐个调 `run`。

### 3.4 `ls` —— 看全部 run

| | |
|---|---|
| 输入 | 无（可选 `--status` `--since`） |
| 产物 | 无（stdout 表格） |
| JSON | `[{run_id, op, p, D, wd, seed, steps, t_grok, status, hypothesis}]` |

`status` 取值：`done` / `running` / `broken`（有 summary 但 config 里假设指纹对不上，就标 broken 并给出原因）。

### 3.5 `fit` —— 把一段曲线变成数字

| | |
|---|---|
| 输入 | `<run_dir>` `--series val_loss` `--range auto｜a,b` `--form logistic｜segmented` `--smooth N` |
| 产物 | `analysis/<series>__<form>.json` + `figures/fit_<series>.png` |
| JSON | `params{t_mid,k,floor,ceiling}` 或 `params{breakpoints[]}`, `ci{}`, `r2`, `aic` |

`analysis/*.json` 必须记录 **pipeline**，保证图能原样重算：

```json
{"run_id": "...", "series": "val_loss", "step_range": [12000, 22000],
 "pipeline": [{"op": "smooth", "params": {"window": 50}},
              {"op": "log", "params": {}}],
 "form": "logistic", "params": {...}, "ci": {...},
 "r2": 0.98, "aic": -1240, "created": "2026-12-25T21:03:00"}
```

### 3.6 `compare` —— 多个 run 叠一张图

| | |
|---|---|
| 输入 | `<run_dir>...` `--align step｜t_mid` `--metrics val_acc` `--tag local` |
| 产物 | `exports/figures/compare_<tag>.png` + `exports/<date>_compare_<tag>.csv` |
| JSON | `figure`, `runs[]`, `align`, `table` |

`--align t_mid` 是归一化坍缩：横轴变成 `step / t_mid`，用来判断不同配置是否落在同一条主曲线上。

---

## 4. 四条规则的落点

规则不写在文档里等人自觉，写在命令的代码里。

| 规则 | 落在哪 | 具体行为 |
|---|---|---|
| **R1 无假设不执行** | `run` 第 0 步 | 假设文件不存在、缺 `Claim` 或缺 `判定标准` → 返回 `missing_claim`，**不启动训练** |
| **R2 入队即固化** | `sweep` 展开网格时 | 每个组合立即写成完整 `config.json`；之后改网格定义不影响已入队任务 |
| **R3 判定标准跑前写死** | `run` 写 config 时 | 存假设文件的 `sha256`；`ls` 对不上就标 `broken` |
| **R4 双输出** | 所有命令 | 图/表给人，JSON 给下游；没有 JSON 的命令视为不合规 |
| **R5 差集披露** | 所有命令 | 必须能回答三问：能做什么（`--list`）、将要做什么（`--dry-run`）、做完用到/没用到什么（JSON 里的 `used`/`unused`/`params_defaulted`）。提示的是**差集**，不是把全集重复一遍 |

---

## 5. 扩展规则（融合优先）

新实验进来时，**按顺序问三个问题，能不新增命令就不新增**：

1. **现有命令组合能不能做？** 能 → 只用组合，不写代码。
   （例：想比较两个 wd → `run` 两次 + `compare`，零新增。）
2. **能不能给现有命令加一个参数？** 能 → 加参数，不动接口形状。
   （例：想换激活函数 → `run --act gelu`。）
3. **能不能加一个输出？** 能 → 加 `--emit` 之类，产物多一个文件。
4. 三条都不行 → **才新增命令**。

新增命令必须满足"同风格清单"，缺一条就不合规矩：

- 单一动词，能用一个词说清它干什么；
- 输入是 `run_dir` 或参数，**不接收"上次的输出文本"**；
- 产物**落盘**（`runs/` 或 `exports/`），不只在内存里；
- 有统一 JSON 信封，失败用错误码表里的码；
- **只读别人的产物，不修改**（除了自己的 `analysis/` 与 `figures/`）；
- 不联网、不删数据、不覆盖已存在的 run；
- 在 §3 和 §2.1 的表格里**登记一行**。

登记完，任何 AI 或任何人都能只看这份文件就正确调用它——这就是"新工具自动融合"的全部含义。

---

## 6. 版本号

`MAJOR.MINOR.PATCH`，与 §3 的命令集合绑定：

| 改动 | 版本位 | 例 |
|---|---|---|
| 修 bug、改文案、调默认值 | PATCH | 0.1.0 → 0.1.1 |
| **新增命令**、给命令加参数、给产物加字段（末尾追加） | MINOR | 0.1.0 → 0.2.0 |
| 改已有参数含义、删字段、改 `metrics.csv` 既有列、改错误码语义 | MAJOR | 0.1.0 → 1.0.0 |

新增命令一律 MINOR，并且必须在本文档 §3 留下一行登记——**没登记的命令等于不存在**。

---

## 附：当前状态（v0.5.0）

| 命令 | 状态 | 说明 |
|---|---|---|
| `run` | ✅ | `train.py`。R1 假设校验、`overrides.txt`、假设指纹、JSON 信封、`--dry-run` 预期耗时齐备 |
| `plot` | ✅ | 符合 R5；统一风格（中文标签、防覆盖、t_grok 标注） |
| `sweep` | ✅ | 展开即冻结（R2），子进程调 `run --from-config`，出汇总表；失败项不中断整批 |
| `ls` | ✅ | 三态判定（done/running/broken），兼容 v0.1 扁平 config |
| `fit` | ✅ | `logistic`（参数 + 95% CI + R² + AIC）与 `segmented`（分位数粗搜 + 最小二乘精修） |
| `compare` | ✅ | 多 run 叠加，`--align t_mid` 归一化坍缩，t_mid 来源如实标注 |

能力边界、融合矩阵、已知不稳点见 `kb/TOOLS.md`。

### 变更记录

| 版本 | 改动 |
|---|---|
| 0.5.0 | `run` 新增 `--split-seed`（默认 -1 跟随 `--seed`，与 0.4 逐位一致；>=0 时与初始化分离，用于把"划分方差"和"初始化方差"分开）；`summary.json` 新增 `split_seed_effective`；`< -1` 建目录前以 `bad_usage` 拒绝 |
| 0.4.0 | `run` 新增 `--batch-size`（0=全批量，与 0.3 逐位一致；>0 有放回采样）；`summary.json` 新增 `batch_size` / `samples_per_step` / `epochs_total`；`--batch-size` 为负时在建目录前以 `bad_usage` 拒绝 |
| 0.3.0 | 实现 `sweep` / `ls` / `fit` / `compare`；抽出公共层 `kit.py`；`run` 补齐 R1/R3/R4；新增 `from-config`、`limit`、`jobs`、`knots`、`fields` 参数；新增产物 `command_log.jsonl`；新增 `kb/TOOLS.md`；统一绘图风格；移除 `run` 里从未生效的 `--eval-every`（PATCH 级：它原本就不做任何事） |
| 0.2.0 | 新增 R5 差集披露；`plot` 按 R5 重写（`--list` / `--dry-run` / used·unused / 防覆盖） |
| 0.1.0 | 目录契约、产物规格、错误码表、R1–R4、`run` 与 `plot` 初版 |

