"""sweep —— 一个（或多个）参数扫多个值（契约 §3.3）。

示例：
    python sweep.py --hypothesis H001 --grid wd=0.1,1.0,3.0 --seeds 0,1 --steps 40000
    python sweep.py --hypothesis H001 --grid layers=1,2 --grid wd=1.0 --tag L

R2 入队即固化：网格在**展开时**就把每个组合写成完整 config 并落到
    exports/<日期>_sweep-<tag>/configs/<run_id>.json
之后无论怎么改命令行，已入队的任务都不会漂移。随后逐个调 run（--from-config）。

产物：
    exports/<日期>_sweep-<tag>/configs/*.json   冻结的完整配置
    exports/<日期>_sweep-<tag>/queue.json       队列清单 + 展开参数
    exports/<日期>_sweep-<tag>.csv              汇总表
最后一行是统一 JSON 信封（契约 §3.0）。
"""
import argparse
import csv
import itertools
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kit

CMD = "sweep"
# seed 不在这里：种子是专门用 --seeds 展开的维度，不该混进基础参数
BASE_KEYS = ["op", "p", "train_frac", "layers", "d_model", "heads", "mlp_ratio",
             "act", "ln", "init_scale", "lr", "wd", "beta2", "warmup", "steps",
             "log_every", "ckpt_at"]


def parse_args():
    ap = kit.Parser(add_help=True, command=CMD)
    ap.add_argument("--hypothesis", default=None)
    ap.add_argument("--grid", action="append", default=[],
                    help="k=v1,v2 可重复；也可 k=v1,v2;k=v3,v4")
    ap.add_argument("--seeds", default="0", help="逗号分隔，如 0,1,2")
    ap.add_argument("--tag", default=None, help="汇总文件名后缀")
    ap.add_argument("--jobs", type=int, default=1, help="并行进程数（默认 1）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 个（试跑用）")
    # 基础参数：与 run 同名同义
    for k, v in [("p", 113), ("op", "add"), ("train-frac", 0.3), ("layers", 1),
                 ("d-model", 128), ("heads", 4), ("mlp-ratio", 4.0), ("act", "relu"),
                 ("init-scale", 1.0), ("lr", 1e-3), ("wd", 1.0), ("beta2", 0.98),
                 ("warmup", 10), ("steps", 40000), ("log-every", 50)]:
        ap.add_argument(f"--{k}", default=v, type=type(v))
    ap.add_argument("--ln", action="store_true")
    ap.add_argument("--ckpt-at", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def parse_grid(specs):
    """'wd=0.1,1.0;layers=1,2' -> {'wd': ['0.1','1.0'], 'layers': ['1','2']}"""
    grid = {}
    for spec in specs:
        for part in spec.split(";"):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise kit.KitError("not_implemented", f"网格项要写成 key=值,值：{part}")
            k, vs = part.split("=", 1)
            grid[k.strip().replace("-", "_")] = [v.strip() for v in vs.split(",") if v.strip()]
    unknown = [k for k in grid if k not in BASE_KEYS]
    if unknown:
        hint = "（种子请用 --seeds 0,1，不要写进 --grid）" if "seed" in unknown else ""
        raise kit.KitError("not_implemented",
                           f"这些键不是可扫的训练参数：{unknown}{hint}；可用：{BASE_KEYS}")
    return grid


def coerce(key, val, default):
    """按默认值的类型转一下，避免 '2' 和 2 混着进 config。"""
    t = type(default)
    try:
        if t is bool:
            return val in ("1", "true", "True", "yes")
        if t is int:
            return int(float(val))
        return float(val)
    except (TypeError, ValueError):
        raise kit.KitError("not_implemented", f"{key} 的值 {val!r} 转不成 {t.__name__}")


def main():
    args = parse_args()

    if args.list:
        print("可扫的键（其余同 run 的基础参数）：")
        for k in BASE_KEYS:
            print(f"  {k}")
        print("\n流程旋钮：--hypothesis --grid --seeds --tag --jobs --limit --dry-run")
        kit.ok(CMD, None, [], {"scannable": BASE_KEYS})

    base = {k: getattr(args, k) for k in BASE_KEYS}
    grid = parse_grid(args.grid)
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    if not grid:
        raise kit.KitError("not_implemented", "没给 --grid，sweep 不知道要扫什么")
    if not seeds:
        raise kit.KitError("not_implemented", "没给 --seeds")

    hyp = kit.load_hypothesis(args.hypothesis)          # R1 同样适用

    keys = list(grid)
    combos = list(itertools.product(*[grid[k] for k in keys])) if keys else [()]
    jobs = []
    for combo, seed in itertools.product(combos, seeds):
        params = dict(base)
        params["seed"] = seed
        epi = []
        for k, raw in zip(keys, combo):
            params[k] = coerce(k, raw, base[k])
            epi.append(f"{k}{raw}")
        tag = (args.tag + "-" if args.tag else "") + "-".join(epi) if epi else args.tag
        rid = kit.run_id_for(params["op"], params["p"], params["train_frac"], seed, tag)
        jobs.append({"run_id": rid, "params": params, "hypothesis": hyp["id"],
                     "hypothesis_sha256": hyp["sha256"]})

    if args.limit:
        jobs = jobs[: args.limit]

    stamp = time.strftime("%Y-%m-%d")
    tag = args.tag or "grid"
    outdir = kit.EXPORTS / f"{stamp}_sweep-{tag}"
    rate = kit.throughput()
    eta_each = base["steps"] / rate if rate else None

    if args.dry_run:
        print(f"假设       {hyp['id']}   {hyp['claim'][:60]}")
        print(f"展开       {len(jobs)} 个 run = {len(combos)} 组合 × {len(seeds)} 种子"
              + (f"（--limit 只保留前 {args.limit}）" if args.limit else ""))
        for j in jobs[:6]:
            print(f"  {j['run_id']}")
        if len(jobs) > 6:
            print(f"  …… 还有 {len(jobs) - 6} 个")
        print(f"固化到     {outdir / 'configs'}\\  (R2 入队即固化)")
        if eta_each:
            tot = eta_each * len(jobs) / max(1, args.jobs)
            print(f"预期耗时   单跑约 {kit.fmt_sec(eta_each)}；"
                  f"共约 {kit.fmt_sec(tot)}（--jobs {args.jobs}）")
        else:
            print("预期耗时   无历史 throughput，首次无法估计")
        used = [k for k in keys]
        unused = [k for k in BASE_KEYS if k not in keys and k not in ("op", "p")]
        kit.disclose([("网格", used, unused, f"想扫 --grid {unused[0]}=…" if unused else "")])
        kit.ok(CMD, None, [], {"dry_run": True, "n_jobs": len(jobs),
                               "runs": [j["run_id"] for j in jobs],
                               "outdir": str(outdir),
                               "eta_s": int(eta_each * len(jobs) / max(1, args.jobs)) if eta_each else None})

    # R2：先把所有 config 冻结落盘，再开跑
    (outdir / "configs").mkdir(parents=True, exist_ok=True)
    for j in jobs:
        cfg = {"run_id": j["run_id"],
               "hypothesis": {"id": hyp["id"], "sha256": hyp["sha256"], "path": hyp["path"]},
               "params": j["params"], "frozen_by": "sweep",
               "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        j["config"] = str(kit.write_json(outdir / "configs" / f"{j['run_id']}.json", cfg))
    kit.write_json(outdir / "queue.json",
                   {"hypothesis": hyp["id"], "grid": grid, "seeds": seeds,
                    "n_jobs": len(jobs), "runs": [j["run_id"] for j in jobs],
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S")})

    print(f"[queue] {len(jobs)} 个任务已冻结到 {outdir / 'configs'}", flush=True)

    def run_one(j):
        cmd = [sys.executable, str(kit.ROOT / "train.py"), "--from-config", j["config"],
               "--hypothesis", hyp["id"]]
        t0 = time.time()
        r = subprocess.run(cmd, cwd=kit.ROOT, capture_output=True, text=True)
        last = [ln for ln in r.stdout.strip().splitlines() if ln.startswith("{")]
        envelope = None
        if last:
            try:
                import json
                envelope = json.loads(last[-1])
            except json.JSONDecodeError:
                envelope = None
        return {"run_id": j["run_id"], "code": r.returncode, "wall": round(time.time() - t0, 1),
                "envelope": envelope, "stderr": r.stderr[-400:]}

    results = []
    if args.jobs > 1:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for res in pool.map(run_one, jobs):
                results.append(res)
                print(f"[done] {res['run_id']} code={res['code']}", flush=True)
    else:
        for j in jobs:
            res = run_one(j)
            results.append(res)
            print(f"[done] {res['run_id']} code={res['code']} ({kit.fmt_sec(res['wall'])})",
                  flush=True)

    # 汇总表
    rows, failures = [], []
    for j, res in zip(jobs, results):
        summ = kit.read_json(kit.RUNS / j["run_id"] / "summary.json") or {}
        p = j["params"]
        row = {"run_id": j["run_id"], "op": p["op"], "p": p["p"],
               "D": int(round(p["train_frac"] * 100)), "layers": p["layers"],
               "d_model": p["d_model"], "wd": p["wd"], "lr": p["lr"], "seed": p["seed"],
               "steps": p["steps"], "t_grok": summ.get("t_grok"),
               "final_val_acc": summ.get("final_val_acc"),
               "wall_time_s": summ.get("wall_time_s"),
               "status": "done" if res["code"] == 0 and summ else "failed"}
        rows.append(row)
        if row["status"] != "done":
            failures.append({"run_id": j["run_id"], "code": res["code"],
                             "stderr": res["stderr"]})

    table = kit.EXPORTS / f"{stamp}_sweep-{tag}.csv"
    kit.EXPORTS.mkdir(exist_ok=True)
    with open(table, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    hit = sum(1 for r in rows if r["t_grok"])
    print(f"[table] {table}  | {hit}/{len(rows)} 个 run 出现顿悟(t_grok)")
    if failures:
        print(f"[!] {len(failures)} 个失败，stderr 摘要：{failures[0]['stderr'][:200]}")
    kit.ok(CMD, None, [str(table), str(outdir / "queue.json")],
           {"runs": [r["run_id"] for r in rows], "table": str(table),
            "n_jobs": len(rows), "failures": failures,
            "used": keys, "unused": [k for k in BASE_KEYS if k not in keys]})


if __name__ == "__main__":
    kit.guard(CMD, main)
