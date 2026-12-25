"""compare —— 多个 run 叠一张图（契约 §3.6）。

示例：
    python compare.py runs/A runs/B --metrics val_acc
    python compare.py runs/A runs/B --align t_mid        # 归一化坍缩：横轴变 step/t_mid
    python compare.py runs/A runs/B --metrics val_acc,val_loss --xlog --tag wd

产物：
    exports/figures/compare_<tag>.png
    exports/<日期>_compare_<tag>.csv     每个 run 的 t_grok / t_mid / 终值
--align t_mid 用来判断不同配置是否落在同一条主曲线上。
"""
import argparse
import csv
import glob
import time
from pathlib import Path

import kit

plt = kit.style()
CMD = "compare"


def parse_args():
    ap = kit.Parser(add_help=True, command=CMD)
    ap.add_argument("run_dirs", nargs="*")
    ap.add_argument("--metrics", default="val_acc")
    ap.add_argument("--align", default="step", choices=["step", "t_mid"])
    ap.add_argument("--xlog", action="store_true")
    ap.add_argument("--smooth", type=int, default=None)
    ap.add_argument("--tag", default="cmp")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def ema(v, w):
    if not w or w < 2:
        return v
    a = 2.0 / (w + 1.0)
    out, prev = [], None
    for x in v:
        prev = x if prev is None else a * x + (1 - a) * prev
        out.append(prev)
    return out


def make_labels(run_dirs):
    """图例用参数说话，不用一长串 run_id：'add D30 wd3.0 s0'。

    只用区分度最低但够用的几项；如果两个 run 这几项一样，再补 tag/index，
    否则图例重名等于没标。
    """
    def brief(rd):
        cfg = kit.read_json(Path(rd) / "config.json") or {}
        p = cfg.get("params") or cfg or {}
        if "op" not in p:
            return Path(rd).name
        d = int(round((p.get("train_frac") or 0) * 100))
        return f"{p.get('op')} D{d} wd{p.get('wd')} s{p.get('seed')}"

    labels = {Path(rd).name: brief(rd) for rd in run_dirs}
    seen = {}
    for name, base in labels.items():
        seen.setdefault(base, []).append(name)
    for base, group in seen.items():
        if len(group) > 1:
            for i, name in enumerate(group):
                tail = name.split("-s")[-1]
                tail = tail.split("-", 1)[1] if "-" in tail else ""
                labels[name] = f"{base} · {tail or f'#{i+1}'}"
    return labels


def t_mid_of(run_dir):
    """优先读 fit 写下的 t_mid；没有就用 val_acc 首达 0.9 当代理，并如实标注来源。"""
    for pattern, src in ((f"{run_dir}/analysis/val_acc__logistic*.json", "fit:val_acc"),
                         (f"{run_dir}/analysis/*__logistic*.json", "fit:其他序列")):
        hits = sorted(glob.glob(pattern))
        if hits:
            rec = kit.read_json(hits[0]) or {}
            tm = (rec.get("params") or {}).get("t_mid")
            if tm:
                return float(tm), f"{src}:{Path(hits[0]).name}"
    cols = kit.read_metrics(run_dir)
    g = kit.grok_step(cols)
    return (float(g) if g else None), ("grok_step 代理" if g else "无 t_mid")


def main():
    args = parse_args()

    if args.list:
        print("可叠的指标：任意 metrics.csv 列（各 run 取交集）")
        print("对齐方式：--align step（原始步数）｜ --align t_mid（step/t_mid 归一化）")
        kit.ok(CMD, None, [], {"align": ["step", "t_mid"]})

    if len(args.run_dirs) < 2:
        raise kit.KitError("not_implemented", "compare 至少给两个 run 目录")

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    loaded, tmids, sources = {}, {}, {}
    labels = make_labels(args.run_dirs)
    for rd in args.run_dirs:
        d = Path(rd)
        cols = kit.read_metrics(d)
        miss = [m for m in metrics if m not in cols]
        if miss:
            raise kit.KitError("unknown_series", f"{d.name} 没有 {miss} 列")
        loaded[d.name] = cols
        tmids[d.name], sources[d.name] = t_mid_of(d)

    if args.align == "t_mid":
        lack = [k for k, v in tmids.items() if not v]
        if lack:
            raise kit.KitError("range_empty",
                               f"这些 run 没有 t_mid，无法归一化：{lack}；先跑 fit 或改用 --align step")

    all_cols = [c for c in kit.METRIC_COLS if c != "step"]
    used = [m for m in metrics if m not in ("step",)]
    unused = [c for c in all_cols if c not in metrics]

    stamp = time.strftime("%Y-%m-%d")
    fig_path, note = kit.no_overwrite(kit.EXPORTS / "figures" / f"compare_{args.tag}.png")
    csv_path = kit.EXPORTS / f"{stamp}_compare_{args.tag}.csv"

    if args.dry_run:
        print(f"run        {len(loaded)} 个：{list(loaded)}")
        print(f"指标       {used}")
        if unused:
            print(f"未绘制     {unused}   ← 加 --metrics {unused[0]} 可看")
        print(f"对齐       {args.align}" + ("" if args.align == "step" else "（横轴 = step / t_mid）"))
        for k, v in tmids.items():
            print(f"  t_mid[{k}] = {v if v else '—'}  ({sources[k]})")
        print(f"产物       {fig_path}" + (f"  ← {note}" if note else ""))
        print(f"           {csv_path}")
        kit.ok(CMD, None, [], {"dry_run": True, "runs": list(loaded), "align": args.align,
                               "used": used, "unused": unused, "t_mid": tmids,
                               "t_mid_source": sources})

    n = len(used)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 4), squeeze=False)
    axes = axes[0]
    for ax, m in zip(axes, used):
        for rid, cols in loaded.items():
            x = cols["step"]
            if args.align == "t_mid":
                x = [s / tmids[rid] for s in x]
            y = ema(cols[m], args.smooth) if args.smooth else cols[m]
            ax.plot(x, y, lw=1.6, label=labels.get(rid, rid))
        if m.endswith("acc"):
            ax.set_ylim(-0.02, 1.02)
        if m.endswith("loss"):
            ax.set_yscale("log")
        if args.xlog and args.align == "step":
            ax.set_xscale("log")
        ax.set_title(kit.LABELS.get(m, m))
        ax.set_xlabel("训练步数 / t_mid（归一化）" if args.align == "t_mid" else "训练步数")
        ax.legend()
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=args.dpi)
    plt.close(fig)

    kit.EXPORTS.mkdir(exist_ok=True)
    rows = []
    for rid, cols in loaded.items():
        row = {"run_id": rid, "label": labels.get(rid, rid), "align": args.align,
               "t_grok": kit.grok_step(cols),
               "t_mid": tmids[rid], "t_mid_source": sources[rid]}
        for m in used:
            row[f"final_{m}"] = cols[m][-1]
        rows.append(row)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"saved {fig_path}")
    print(f"saved {csv_path}")
    if unused:
        print(f"未绘制：{unused}")
    for rid, v in tmids.items():
        print(f"t_mid[{rid}] = {v if v else '—'}  ({sources[rid]})")

    kit.ok(CMD, None, [str(fig_path), str(csv_path)],
           {"figure": str(fig_path), "runs": list(loaded), "align": args.align,
            "table": rows, "used": used, "unused": unused, "t_mid_source": sources})


if __name__ == "__main__":
    kit.guard(CMD, main)
