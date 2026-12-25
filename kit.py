"""kit —— 六个命令的公共层。

它本身不是命令，只被 run/plot/sweep/ls/fit/compare import。
所有"纪律"都在这里落地一次，命令各自只写自己的业务：

    R1 无假设不执行   -> load_hypothesis()
    R2 入队即固化     -> freeze_config()
    R3 判定标准写死   -> hypothesis.sha256 写进 config.json，ls 去比对
    R4 双输出         -> ok()/die() 统一信封，同时落盘 command_log.jsonl
    R5 差集披露       -> disclose()

契约：CONTRACT.md（同版本号）。
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
EXPORTS = ROOT / "exports"
KB = ROOT / "kb" / "hypotheses"

# 契约 §3.0 错误码表（闭合集，新增必须先登记）
ERRORS = {
    "missing_claim": "假设文件不存在，或缺 Claim / 判定标准",
    "bad_hypothesis_link": "config 里的 hypothesis_id 指向不存在的文件",
    "run_exists": "目标目录已存在",
    "no_metrics": "run 目录里没有 metrics.csv",
    "unknown_series": "指定的指标列不存在",
    "range_empty": "选定的步数区间内没有数据",
    "fit_no_converge": "拟合未收敛",
    "not_implemented": "命令存在但该选项未实现",
    "bad_usage": "命令行参数本身不合法（拼错、越界、互斥冲突）",
}

METRIC_COLS = ["step", "train_loss", "train_acc", "val_loss", "val_acc",
               "wnorm", "lr", "elapsed_s"]

# 图画给人看，标签用中文；JSON 里永远是英文字段名，两边不混
LABELS = {"train_loss": "训练损失", "train_acc": "训练准确率",
          "val_loss": "验证损失", "val_acc": "验证准确率",
          "wnorm": "权重范数 ‖θ‖", "lr": "学习率", "elapsed_s": "已用时间 (s)"}


class KitError(Exception):
    """带错误码的失败，命令层统一转成信封。"""

    def __init__(self, code, hint, **extra):
        super().__init__(hint)
        assert code in ERRORS, f"未登记的错误码：{code}"
        self.code = code
        self.hint = hint
        self.extra = extra


# ---------------------------------------------------------------- 信封（R4）

def _log_envelope(payload, run_id):
    """信封同时落盘：run 级写进 run 目录，跨 run 的写进 exports。"""
    try:
        if run_id and (RUNS / run_id).exists():
            path = RUNS / run_id / "command_log.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            EXPORTS.mkdir(exist_ok=True)
            path = EXPORTS / "command_log.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except OSError:
        pass  # 记日志失败不阻断命令


def _finish(payload, code):
    print(json.dumps(payload, ensure_ascii=False))
    _log_envelope(payload, payload.get("run_id"))
    sys.exit(code)


def ok(command, run_id=None, artifacts=(), result=None):
    _finish({"ok": True, "command": command, "run_id": run_id,
             "artifacts": list(artifacts), "result": result or {}, "error": None}, 0)


def die(command, code, hint, run_id=None, **extra):
    payload = {"ok": False, "command": command, "run_id": run_id, "error": code,
               "hint": hint, "artifacts": []}
    payload.update(extra)
    _finish(payload, 1)


def guard(command, fn, run_id=None):
    """把 KitError 变成信封的语法糖。"""
    try:
        fn()
    except KitError as e:
        die(command, e.code, e.hint, run_id, **e.extra)


class Parser(argparse.ArgumentParser):
    """参数写错也要吐 JSON 信封——否则 AI 拿到的是半截 usage 文本，没法解析。

    契约 §3.0 要求最后一行永远是信封，argparse 默认行为不满足，这里补上。
    """

    def __init__(self, *a, command=None, **kw):
        self.command = command
        super().__init__(*a, **kw)

    def error(self, message):
        print(json.dumps({"ok": False, "command": self.command or "?",
                          "run_id": None, "error": "bad_usage",
                          "hint": message, "artifacts": []}, ensure_ascii=False))
        sys.exit(2)


# ---------------------------------------------------------------- 通用小件

def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path, obj, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=indent), encoding="utf-8")
    return path


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def no_overwrite(path):
    """产物防覆盖：重名就加时间后缀，绝不静默覆盖。"""
    path = Path(path)
    if not path.exists():
        return path, ""
    alt = path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}{path.suffix}")
    return alt, f"已存在同名文件，本次另存为 {alt.name}"


# ---------------------------------------------------------------- 假设（R1 / R3）

def _frontmatter(text):
    """解析最简 frontmatter：只认 key: value，够用即可。"""
    meta, body = {}, text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            for line in parts[1].splitlines():
                line = line.strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                meta[k.strip()] = v.split("#")[0].strip()
            body = parts[2]
    return meta, body


def _section(body, name):
    """取 '## name' 到下一个 '##' 之间的正文。"""
    lines, grab = body.splitlines(), False
    out = []
    for line in lines:
        if line.strip().startswith("## "):
            grab = line.strip()[3:].strip() == name
            continue
        if grab:
            out.append(line)
    return "\n".join(out).strip()


def load_hypothesis(ref):
    """ref 可以是 H001，也可以是路径。返回 dict；不合规就抛 missing_claim。"""
    if not ref:
        raise KitError("missing_claim", "没有给 --hypothesis：契约 R1 要求先写假设再跑")
    p = Path(ref)
    if not p.exists():
        cand = sorted(KB.glob(f"{ref}*.md")) if KB.exists() else []
        if not cand:
            raise KitError("missing_claim",
                           f"找不到假设文件：{ref}（已找过 {KB}）",
                           tried=str(KB))
        p = cand[0]
    text = p.read_text(encoding="utf-8")
    meta, body = _frontmatter(text)
    claim = _section(body, "Claim")
    crit = _section(body, "判定标准")
    miss = [n for n, v in (("Claim", claim), ("判定标准", crit)) if not v]
    if not meta.get("id"):
        miss.append("frontmatter.id")
    if miss:
        raise KitError("missing_claim", f"{p} 缺少：{', '.join(miss)}", file=str(p))
    return {"id": meta["id"], "path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
            "status": meta.get("status", "PROPOSED"), "claim": claim, "criterion": crit,
            "sha256": sha256_text(text)}


def verify_hypothesis_fingerprint(cfg):
    """R3：config 里存的 sha256 和假设文件当前内容比。返回 (ok, 原因)。"""
    h = (cfg or {}).get("hypothesis") or {}
    hid, want = h.get("id"), h.get("sha256")
    if not hid:
        return True, None
    cand = sorted(KB.glob(f"{hid}*.md")) if KB.exists() else []
    if not cand:
        return False, f"bad_hypothesis_link：假设 {hid} 的文件已不在 kb/hypotheses/"
    got = sha256_text(cand[0].read_text(encoding="utf-8"))
    if want and got != want:
        return False, f"假设 {hid} 的内容在跑后被改过（指纹不一致）"
    return True, None


# ---------------------------------------------------------------- run 目录

def run_id_for(op, p, train_frac, seed, tag=None):
    d = f"{int(round(train_frac * 100))}"
    rid = f"{time.strftime('%Y-%m-%d')}_{op}-p{p}-D{d}-s{seed}"
    return f"{rid}-{tag}" if tag else rid


def ensure_new_run(run_dir):
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise KitError("run_exists", f"{run_dir} 已存在；契约规定永不覆盖，换个 tag 或 seed")
    return run_dir


def read_metrics(run_dir):
    path = Path(run_dir) / "metrics.csv"
    if not path.exists():
        raise KitError("no_metrics", f"找不到 {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise KitError("no_metrics", f"{path} 是空的")
    cols = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (TypeError, ValueError):
                vals.append(float("nan"))
        cols[k] = vals
    return cols


def grok_step(cols, thr=0.9):
    if "val_acc" not in cols or "step" not in cols:
        return None
    for s, a in zip(cols["step"], cols["val_acc"]):
        if a >= thr:
            return int(s)
    return None


def list_runs():
    if not RUNS.exists():
        return []
    return sorted([d for d in RUNS.iterdir() if d.is_dir()], key=lambda d: d.name)


def run_status(run_dir):
    """done / running / broken（契约 §3.4）。"""
    cfg = read_json(Path(run_dir) / "config.json") or {}
    summ = read_json(Path(run_dir) / "summary.json")
    good, why = verify_hypothesis_fingerprint(cfg)
    if not good:
        return "broken", why, cfg, summ
    if summ is None:
        return "running", "还没有 summary.json", cfg, summ
    return "done", None, cfg, summ


# ---------------------------------------------------------------- 环境

def env_info(device="cpu"):
    try:
        import torch
        torch_v = torch.__version__
        if device == "cuda":
            gpu = torch.cuda.get_device_name(0)
        else:
            gpu = None
    except Exception:
        torch_v, gpu = None, None
    return {"python": sys.version.split()[0], "torch": torch_v, "device": device,
            "gpu": gpu, "git_commit": git_commit()}


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def throughput():
    """从历史 run 估本机 it/s（跑之前就能报预期耗时）。"""
    rates = []
    for d in list_runs()[-6:]:
        s = read_json(d / "summary.json") or {}
        steps, wall = s.get("steps"), s.get("wall_time_s")
        if steps and wall:
            rates.append(steps / wall)
    if not rates:
        return None
    rates.sort()
    return rates[len(rates) // 2]


def fmt_sec(sec):
    sec = int(max(0, sec))
    h, m = sec // 3600, (sec % 3600) // 60
    return f"{h}h{m:02d}m" if h else f"{m}m{sec % 60:02d}s"


# ---------------------------------------------------------------- 绘图风格

def style():
    """统一的绘图风格：中文字体可用 + 一致的字号/网格/配色。

    所有出图命令都调它，图才会长得一样——这也是'工具稳定'的一部分：
    同一份数据，任何时候画出来都应该是同一张图。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                 "Source Han Sans SC", "PingFang SC"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams.update({
        "axes.unicode_minus": False,      # 负号别变成方块
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "figure.autolayout": False,
    })
    return plt


# ---------------------------------------------------------------- R5 差集披露

def disclose(items):
    """items = [(类别, 已用, 未用, 提示)]，只打差集，不重复全集。"""
    for cat, used, unused, hint in items:
        if unused:
            print(f"{cat:<8} 已用 {used}")
            print(f"{'':<8} 未用 {unused}" + (f"   ← {hint}" if hint else ""))
