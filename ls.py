"""ls —— 看全部 run（契约 §3.4）。

示例：
    python ls.py                        全部 run 一张表
    python ls.py --status broken        只看指纹对不上的
    python ls.py --since 2026-12-25     只看这天之后的
    python ls.py --list                 能列出哪些字段

产物：无（stdout 表格）；JSON 里给结构化清单，供 AI 直接读。
status 三态：done / running（无 summary）/ broken（假设指纹对不上，附原因）。
"""
import argparse
import sys

import kit

CMD = "ls"
FIELDS = ["run_id", "op", "p", "D", "layers", "wd", "seed", "steps",
          "t_grok", "final_val_acc", "status", "hypothesis"]


def parse_args():
    ap = kit.Parser(add_help=True, command=CMD)
    ap.add_argument("--status", default=None, choices=["done", "running", "broken"])
    ap.add_argument("--since", default=None, help="YYYY-MM-DD，按 run 目录名日期前缀筛")
    ap.add_argument("--fields", default=None, help="逗号分隔的列，默认核心几列")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()

    if args.list:
        print("可用字段：")
        for f in FIELDS:
            print(f"  {f}")
        kit.ok(CMD, None, [], {"fields": FIELDS})

    cols = [c.strip() for c in args.fields.split(",")] if args.fields else \
        ["run_id", "op", "p", "D", "wd", "seed", "steps", "t_grok", "status"]
    bad = [c for c in cols if c not in FIELDS]
    if bad:
        raise kit.KitError("unknown_series", f"没有这些字段：{bad}；可用：{FIELDS}")

    dirs = kit.list_runs()
    if args.since:
        dirs = [d for d in dirs if d.name[:10] >= args.since]

    rows, notes = [], []
    for d in dirs:
        status, why, cfg, summ = kit.run_status(d)
        if why and status != "running":
            notes.append(f"{d.name}: {why}")
        # 兼容旧格式：v0.1 的 config.json 是扁平 args，没有 params 段
        p = (cfg or {}).get("params") or cfg or {}
        summ = summ or {}
        t_grok = summ.get("t_grok", summ.get("grok_step(val_acc>=0.9)"))
        rows.append({
            "run_id": d.name,
            "op": p.get("op"), "p": p.get("p"),
            "D": int(round(p["train_frac"] * 100)) if p.get("train_frac") is not None else None,
            "layers": p.get("layers"), "wd": p.get("wd"), "seed": p.get("seed"),
            "steps": summ.get("steps") or p.get("steps"),
            "t_grok": t_grok,
            "final_val_acc": summ.get("final_val_acc"),
            "status": status,
            "hypothesis": ((cfg or {}).get("hypothesis") or {}).get("id"),
        })

    if args.status:
        rows = [r for r in rows if r["status"] == args.status]

    if args.dry_run:
        print(f"将列出 {len(rows)} 个 run，列：{cols}")
        kit.ok(CMD, None, [], {"dry_run": True, "count": len(rows), "fields": cols})

    if not rows:
        print("（没有符合条件的 run）")
        kit.ok(CMD, None, [], {"runs": [], "count": 0})

    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))

    n_broken = sum(1 for r in rows if r["status"] == "broken")
    n_running = sum(1 for r in rows if r["status"] == "running")
    print(f"\n共 {len(rows)} 个：done {len(rows)-n_broken-n_running} | running {n_running} | broken {n_broken}")
    for n in notes:
        print(f"  [!] {n}")

    kit.ok(CMD, None, [], {"runs": rows, "count": len(rows),
                           "broken": [r["run_id"] for r in rows if r["status"] == "broken"],
                           "notes": notes})


if __name__ == "__main__":
    kit.guard(CMD, main)
