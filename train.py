"""run —— 跑一次训练（契约 §3.1，命令名 run，文件仍叫 train.py）。

示例：
    python train.py --hypothesis H001 --op add --p 113 --train-frac 0.3 --steps 40000

第 0 步是假设校验（R1）：假设文件不存在、缺 Claim 或缺判定标准，一律不启动训练。
产物（runs/<run_id>/）：config.json overrides.txt metrics.csv summary.json
                        ckpt_step*.pt tb/ command_log.jsonl
最后一行永远是统一 JSON 信封（契约 §3.0）。

R5：--list 看全部旋钮，--dry-run 看本次将用什么、跑多久，JSON 里回 used/unused。
"""
import argparse
import csv
import json
import math
import shlex
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import kit
from grok.data import make_dataset
from grok.model import TinyTransformer

CMD = "run"

# 这些旋钮会进 config 的 params；--hypothesis/--run-id 等流程参数不进
TRAIN_KEYS = ["op", "p", "train_frac", "layers", "d_model", "heads", "mlp_ratio",
              "act", "ln", "init_scale", "lr", "wd", "beta2", "warmup", "batch_size",
              "steps", "log_every", "ckpt_at", "seed", "split_seed"]


def parse_args():
    ap = kit.Parser(add_help=True, command=CMD)
    # 流程
    ap.add_argument("--hypothesis", default=None, help="H001 或假设文件路径（必填）")
    ap.add_argument("--run-id", default=None, help="缺省按 <日期>_<op>-p<p>-D<pct>-s<seed> 生成")
    ap.add_argument("--tag", default=None, help="run_id 后缀，同参数多跑几次时用来区分")
    ap.add_argument("--from-config", default=None, help="sweep 固化的 config.json（R2）")
    ap.add_argument("--out", default=None, help="直接指定目录（旧用法，与 --run-id 互斥）")
    # 训练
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
    ap.add_argument("--batch-size", type=int, default=0,
                    help="0=全批量（默认，1 step=1 epoch）；>0 每步有放回采这么多样本")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-at", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=-1,
                    help="数据划分用种子；-1=跟随 --seed（默认，即旧行为）")
    ap.add_argument("--tensorboard", action="store_true")
    # R5
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    logits = model(x)
    return F.cross_entropy(logits, y).item(), (logits.argmax(-1) == y).float().mean().item()


def weight_norm(model):
    return math.sqrt(sum((q.detach().float() ** 2).sum().item() for q in model.parameters()))


def resolve_params(args, frozen=None):
    """把 CLI 与冻结 config 合成最终 params。冻结值优先，冲突要披露（R2）。"""
    cli = {k: getattr(args, k) for k in TRAIN_KEYS}
    if not frozen:
        return cli, []
    params = dict(frozen.get("params") or {})
    drift = [k for k in TRAIN_KEYS if k in cli and params.get(k, cli[k]) != cli[k]]
    return params, drift


def main():
    args = parse_args()

    if args.list:
        print("可调旋钮（run）：")
        for k in TRAIN_KEYS:
            v = getattr(args, k)
            print(f"  --{k.replace('_', '-'):<12} 当前 {v}")
        print("\n流程旋钮：--hypothesis --run-id --tag --from-config --dry-run")
        kit.ok(CMD, None, [], {"knobs": TRAIN_KEYS,
                               "flow": ["hypothesis", "run_id", "tag", "from_config"]})

    frozen = None
    if args.from_config:
        frozen = kit.read_json(args.from_config)
        if frozen is None:
            raise SystemExit(kit.die(CMD, "missing_claim",
                                     f"--from-config 指向的文件读不出来：{args.from_config}"))
    params, drift = resolve_params(args, frozen)

    # R1：第 0 步必须是假设校验，不通过就不建目录、不加载数据
    hyp_ref = args.hypothesis or (frozen or {}).get("hypothesis", {}).get("id")
    hyp = kit.load_hypothesis(hyp_ref)
    if frozen and (frozen.get("hypothesis") or {}).get("sha256") != hyp["sha256"]:
        kit.disclose([("假设", f"{hyp['id']} 指纹已变",
                       "入队时固化的假设和现在不一致", "R2/R3：冻结的 config 与当前假设对不上，请确认")])

    rid = (frozen or {}).get("run_id") or args.run_id or \
        kit.run_id_for(params["op"], params["p"], params["train_frac"], params["seed"], args.tag)
    run_dir = Path(args.out) if args.out else kit.RUNS / rid
    if run_dir.exists():
        raise SystemExit(kit.die(CMD, "run_exists",
                                 f"{run_dir} 已存在；契约规定永不覆盖，加 --tag 或换 --seed", rid))

    rate = kit.throughput()
    eta = params["steps"] / rate if rate else None
    # R5：哪些参数是默认值（没在命令行里显式给）——只提示差集，不重复全集
    toks = set(shlex.split(" ".join(sys.argv)))
    defaulted = [k for k in TRAIN_KEYS if f"--{k.replace('_', '-')}" not in toks]

    if args.dry_run:
        print(f"run_id     {rid}")
        print(f"假设       {hyp['id']} ({hyp['path']}) status={hyp['status']}")
        print(f"Claim      {hyp['claim'][:60]}{'…' if len(hyp['claim']) > 60 else ''}")
        print(f"参数       " + ", ".join(f"{k}={v}" for k, v in params.items()))
        if drift:
            print(f"覆盖提示   CLI 与冻结值冲突的项：{drift}（以冻结值为准）")
        print(f"产物       {run_dir}\\  (config.json, overrides.txt, metrics.csv, summary.json)")
        print(f"预期耗时   约 {kit.fmt_sec(eta)}" if eta else "预期耗时   无历史数据，首次跑无法估计")
        kit.ok(CMD, rid, [], {"dry_run": True, "run_id": rid, "params": params,
                              "hypothesis": hyp["id"], "eta_s": int(eta) if eta else None,
                              "params_defaulted": defaulted})

    # ---- 正式开跑
    # 参数合法性必须在建目录之前判完，否则会留下空 run 目录（污染 runs/）
    bs = int(params.get("batch_size") or 0)
    if bs < 0:
        raise SystemExit(kit.die(CMD, "bad_usage",
                                 f"--batch-size 不能为负（当前 {bs}）；0 表示全批量", rid))
    ss = int(params.get("split_seed", -1))
    if ss < -1:
        raise SystemExit(kit.die(CMD, "bad_usage",
                                 f"--split-seed 只能是 -1（跟随 --seed）或 >=0，当前 {ss}", rid))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(params["seed"])
    run_dir.mkdir(parents=True, exist_ok=False)

    cfg = {"run_id": rid, "command": CMD,
           "hypothesis": {"id": hyp["id"], "sha256": hyp["sha256"], "path": hyp["path"]},
           "params": params, "env": kit.env_info(dev),
           "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    kit.write_json(run_dir / "config.json", cfg)
    # 原始命令行：原样一行，事后能看出这次是怎么被叫起来的
    (run_dir / "overrides.txt").write_text(" ".join(shlex.quote(a) for a in sys.argv) + "\n",
                                           encoding="utf-8")

    split_seed_arg = int(params.get("split_seed", -1))
    split_seed = split_seed_arg if split_seed_arg >= 0 else int(params["seed"])
    (xtr, ytr), (xva, yva), p = make_dataset(params["p"], params["op"],
                                             params["train_frac"], split_seed)
    if split_seed_arg >= 0 and split_seed_arg != int(params["seed"]):
        print(f"[split] 切分种子 {split_seed}（与初始化种子 {params['seed']} 分离）", flush=True)
    xtr, ytr, xva, yva = xtr.to(dev), ytr.to(dev), xva.to(dev), yva.to(dev)

    model = TinyTransformer(p=p, d_model=params["d_model"], n_heads=params["heads"],
                            n_layers=params["layers"], mlp_ratio=params["mlp_ratio"],
                            act=params["act"], use_ln=params["ln"],
                            init_scale=params["init_scale"]).to(dev)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[init] {rid} | 参数 {n_params/1e6:.3f}M | train {len(ytr)} | val {len(yva)} | {dev}"
          + (f" | 预期 {kit.fmt_sec(eta)}" if eta else ""), flush=True)
    print(f"[假设] {hyp['id']} :: {hyp['claim'][:70]}", flush=True)

    # 每步样本数：0 或 >= 训练集大小视为全批量（1 step = 1 epoch）
    n_tr = len(ytr)
    use_sample = 0 < bs < n_tr
    gen = torch.Generator().manual_seed(int(params["seed"]) * 7919 + 13)
    xb, yb = xtr, ytr
    if use_sample:
        print(f"[batch] 每步 {bs} 条（有放回采样），1 epoch ≈ {n_tr / bs:.2f} 步", flush=True)
    elif bs:
        print(f"[batch] --batch-size={bs} >= 训练集 {n_tr}，按全批量处理", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"],
                            weight_decay=params["wd"], betas=(0.9, params["beta2"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, params["warmup"])))

    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(run_dir / "tb"))

    ckpt_steps = {int(s) for s in str(params["ckpt_at"]).split(",") if s.strip()}
    with open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(kit.METRIC_COLS)

        t0 = time.time()
        grok = None
        first_reach = {}
        step_times = []
        last = (float("nan"),) * 4

        for step in range(1, params["steps"] + 1):
            ts = time.time()
            model.train()
            if use_sample:
                idx = torch.randint(0, n_tr, (bs,), generator=gen).to(dev)
                xb, yb = xtr[idx], ytr[idx]
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step_times.append(time.time() - ts)
            if len(step_times) > 200:
                step_times.pop(0)

            if step % params["log_every"] == 0 or step == params["steps"]:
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
                if grok is None and va_acc >= 0.9:
                    grok = step

                if writer:
                    for k, v in [("train/loss", tr_loss), ("train/acc", tr_acc),
                                 ("val/loss", va_loss), ("val/acc", va_acc),
                                 ("norm/weight", wn)]:
                        writer.add_scalar(k, v, step)

                sps = 1.0 / (sum(step_times) / len(step_times))
                print(f"step {step:>6}/{params['steps']} | train acc {tr_acc:.3f} loss {tr_loss:.4f}"
                      f" | val acc {va_acc:.3f} loss {va_loss:.4f} | ‖θ‖ {wn:6.2f}"
                      f" | {sps:.1f} it/s | 剩余 {kit.fmt_sec((params['steps'] - step) / sps)}",
                      flush=True)

                if step in ckpt_steps:
                    torch.save({"step": step, "model": model.state_dict(),
                                "params": params, "run_id": rid},
                               run_dir / f"ckpt_step{step}.pt")

    if writer:
        writer.close()

    wall = round(time.time() - t0, 1)
    summary = {"run_id": rid, "hypothesis": hyp["id"], "params": n_params,
               "steps": params["steps"],
               "batch_size": bs if use_sample else n_tr,
               "samples_per_step": bs if use_sample else n_tr,
               "epochs_total": round(params["steps"] * (bs if use_sample else n_tr) / n_tr, 3),
               "split_seed_effective": split_seed,
               "final_train_loss": last[0], "final_train_acc": last[1],
               "final_val_loss": last[2], "final_val_acc": last[3],
               "t_grok": grok, "first_reach": {str(k): v for k, v in first_reach.items()},
               "wall_time_s": wall, "it_per_s": round(params["steps"] / wall, 1) if wall else None}
    kit.write_json(run_dir / "summary.json", summary)

    print(f"[done] t_grok={grok} final_val_acc={last[3]:.4f} wall={kit.fmt_sec(wall)}")
    if summary["t_grok"] is None:
        print(f"[注意] {params['steps']} 步内 val_acc 没到 0.9；若只为验证流程可忽略，"
              f"若要看顿悟则 --steps 还得加大")
    arts = [str(run_dir / n) for n in ("config.json", "overrides.txt", "metrics.csv", "summary.json")]
    kit.ok(CMD, rid, arts,
           {"run_dir": str(run_dir), "summary": {"t_grok": grok,
                                                 "final_val_acc": last[3],
                                                 "wall_time_s": wall},
            "hypothesis": hyp["id"], "params_defaulted": defaulted,
            "params_overridden": drift})


if __name__ == "__main__":
    kit.guard(CMD, main)
