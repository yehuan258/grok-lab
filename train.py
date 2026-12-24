"""Grokking 基线训练。

示例：
    python train.py --op add --p 113 --train-frac 0.3 --steps 40000 --out runs/add-p113-D30

输出（--out 目录下）：
    config.json   完整配置，可复现
    metrics.csv   逐步指标
    tb/           TensorBoard 事件（--tensorboard）
    ckpt_step*.pt 指定步数的检查点（--ckpt-at）
    summary.json  汇总：何时顿悟、最终准确率
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from grok.data import make_dataset
from grok.model import TinyTransformer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--op", default="add", choices=["add", "sub", "mul", "div"])
    ap.add_argument("--train-frac", type=float, default=0.3)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp-ratio", type=float, default=4.0)
    ap.add_argument("--act", default="relu", choices=["relu", "gelu"])
    ap.add_argument("--ln", action="store_true")
    ap.add_argument("--init-scale", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--beta2", type=float, default=0.98)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--ckpt-at", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--tensorboard", action="store_true")
    return ap.parse_args()


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(-1) == y).float().mean().item()
    return loss, acc


def weight_norm(model):
    return math.sqrt(sum((q.detach().float() ** 2).sum().item() for q in model.parameters()))


def fmt_time(sec):
    sec = int(max(0, sec))
    h, m = sec // 3600, (sec % 3600) // 60
    return f"{h}h{m:02d}m" if h else f"{m}m{sec % 60:02d}s"


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps({**vars(args), "torch": torch.__version__, "device": dev}, indent=2),
        encoding="utf-8",
    )

    (xtr, ytr), (xva, yva), p = make_dataset(args.p, args.op, args.train_frac, args.seed)
    xtr, ytr, xva, yva = xtr.to(dev), ytr.to(dev), xva.to(dev), yva.to(dev)

    model = TinyTransformer(
        p=p, d_model=args.d_model, n_heads=args.heads, n_layers=args.layers,
        mlp_ratio=args.mlp_ratio, act=args.act, use_ln=args.ln,
        init_scale=args.init_scale,
    ).to(dev)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[init] 参数 {n_params/1e6:.3f}M | train {len(ytr)} | val {len(yva)} | {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd, betas=(0.9, args.beta2))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)))

    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(out / "tb"))

    ckpt_steps = {int(s) for s in args.ckpt_at.split(",") if s.strip()}
    f = open(out / "metrics.csv", "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["step", "train_loss", "train_acc", "val_loss", "val_acc",
                "wnorm", "lr", "elapsed_s"])

    t0 = time.time()
    grok_step = None
    first_reach = {}
    step_times = []
    last = (float("nan"),) * 4

    for step in range(1, args.steps + 1):
        ts = time.time()
        model.train()
        logits = model(xtr)
        loss = F.cross_entropy(logits, ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        step_times.append(time.time() - ts)
        if len(step_times) > 200:
            step_times.pop(0)

        if step % args.log_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                tr_logits = model(xtr)
                tr_loss = F.cross_entropy(tr_logits, ytr).item()
                tr_acc = (tr_logits.argmax(-1) == ytr).float().mean().item()
            va_loss, va_acc = evaluate(model, xva, yva)
            wn = weight_norm(model)
            el = time.time() - t0
            w.writerow([step, f"{tr_loss:.6f}", f"{tr_acc:.6f}", f"{va_loss:.6f}",
                        f"{va_acc:.6f}", f"{wn:.4f}", f"{sched.get_last_lr()[0]:.6g}",
                        f"{el:.1f}"])
            f.flush()
            last = (tr_loss, tr_acc, va_loss, va_acc)

            for thr in (0.5, 0.9, 0.99):
                if va_acc >= thr and thr not in first_reach:
                    first_reach[thr] = step
            if grok_step is None and va_acc >= 0.9:
                grok_step = step

            if writer:
                for k, v in [("train/loss", tr_loss), ("train/acc", tr_acc),
                             ("val/loss", va_loss), ("val/acc", va_acc),
                             ("norm/weight", wn)]:
                    writer.add_scalar(k, v, step)

            sps = 1.0 / (sum(step_times) / len(step_times))
            eta = (args.steps - step) / sps
            print(f"step {step:>6}/{args.steps} | train acc {tr_acc:.3f} loss {tr_loss:.4f}"
                  f" | val acc {va_acc:.3f} loss {va_loss:.4f} | ‖θ‖ {wn:6.2f}"
                  f" | {sps:.1f} it/s | 剩余 {fmt_time(eta)}", flush=True)

            if step in ckpt_steps:
                torch.save({"step": step, "model": model.state_dict(), "args": vars(args)},
                           out / f"ckpt_step{step}.pt")

    f.close()
    if writer:
        writer.close()

    summary = {
        "params": n_params,
        "steps": args.steps,
        "final_train_loss": last[0], "final_train_acc": last[1],
        "final_val_loss": last[2], "final_val_acc": last[3],
        "grok_step(val_acc>=0.9)": grok_step,
        "first_reach": {str(k): v for k, v in first_reach.items()},
        "wall_time_s": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print("[done]", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
