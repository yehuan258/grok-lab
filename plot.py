"""plot —— 一个 run 出图（契约 v0.2.0，符合 R5 差集披露）。

用法：
    python plot.py runs/<run_id>                   默认两联图：准确率 / 损失
    python plot.py runs/<run_id> --xlog            横轴取 log（展开记忆期）
    python plot.py runs/<run_id> --smooth 50       只影响画出来的线，不改数据
    python plot.py runs/<run_id> --metrics wnorm   只看某一列（逗号分隔可多列）
    python plot.py runs/<run_id> --list            只列可用指标，不画
    python plot.py runs/<run_id> --dry-run         只说要画什么，不画

产物：
    runs/<run_id>/figures/<tag>.png         图（目标重名时自动加时间后缀，不覆盖）
    runs/<run_id>/figures/<tag>.json        这次画了什么、用了什么变换（可重算）
最后一行永远是统一 JSON 信封（契约 §3.0）。
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import kit

plt = kit.style()


def emit(payload, code=0):
    print(json.dumps(payload, ensure_ascii=False))
    sys.exit(code)


def fail(code, hint, **extra):
    emit({"ok": False, "command": "plot", "error": code, "hint": hint,
          "artifacts": [], **extra}, code=1)


def load_metrics(run_dir):
    path = Path(run_dir) / "metrics.csv"
    if not path.exists():
        fail("no_metrics", f"找不到 {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        fail("no_metrics", "metrics.csv 是空的")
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


def ema(vals, window):
    """指数移动平均，只用于绘图，不写回数据。"""
    if not window or window < 2:
        return vals
    alpha = 2.0 / (window + 1.0)
    out, prev = [], None
    for v in vals:
        prev = v if prev is None else alpha * v + (1 - alpha) * prev
        out.append(prev)
    return out


def build_panels(cols, metrics):
    """返回 [(标题, [列名...], 是否 log 纵轴, ylim 或 None)]"""
    if metrics:
        panels = []
        for m in metrics:
            ylog = m.endswith("loss")
            ylim = (-0.02, 1.02) if m.endswith("acc") else None
            panels.append((kit.LABELS.get(m, m), [m], ylog, ylim))
        return panels
    return [("准确率", ["train_acc", "val_acc"], False, (-0.02, 1.02)),
            ("损失（对数轴）", ["train_loss", "val_loss"], True, None)]


def main():
    ap = kit.Parser(add_help=True, command="plot")
    ap.add_argument("run_dir")
    ap.add_argument("--metrics", default=None, help="逗号分隔的列名，或 all")
    ap.add_argument("--xlog", action="store_true", help="横轴取对数")
    ap.add_argument("--smooth", type=int, default=None, help="EMA 窗口（只影响绘图）")
    ap.add_argument("--tag", default=None, help="输出文件名（默认 curves）")
    ap.add_argument("--band", action="store_true",
                    help="把 90%→99% 的跃迁区间涂成浅色带（默认关）")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--list", action="store_true", help="只列可用指标")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cols = load_metrics(run_dir)
    all_cols = list(cols.keys())
    numeric_cols = [c for c in all_cols if c != "step"]

    if args.list:
        for c in numeric_cols:
            n = len(cols[c])
            print(f"  {c:<12} {n} 个点")
        emit({"ok": True, "command": "plot", "run_id": run_dir.name,
              "artifacts": [], "result": {"available": numeric_cols,
                                          "default_drawn": ["train_acc", "val_acc",
                                                            "train_loss", "val_loss"]},
              "error": None})

    if args.metrics:
        metrics = numeric_cols if args.metrics == "all" else \
            [m.strip() for m in args.metrics.split(",") if m.strip()]
        missing = [m for m in metrics if m not in cols]
        if missing:
            fail("unknown_series", f"没有这些列：{missing}；可用：{numeric_cols}")
    else:
        metrics = ["train_acc", "val_acc", "train_loss", "val_loss"]

    panels = build_panels(cols, None if not args.metrics else metrics)
    drawn = [s for _, series, _, _ in panels for s in series]
    unused = [c for c in numeric_cols if c not in drawn]

    tag = args.tag or "curves"
    outdir = run_dir / "figures"
    target = outdir / f"{tag}.png"
    note = ""
    if target.exists():
        target = outdir / f"{tag}_{time.strftime('%H%M%S')}.png"
        note = f"已存在同名图，本次另存为 {target.name}"

    grok = None
    if "val_acc" in cols:
        grok = next((int(s) for s, a in zip(cols["step"], cols["val_acc"])
                     if a >= 0.9), None)

    # 跃迁区间：首达 90% 到首达 99% 之间，用来表示"跃迁有多宽"而不只是一个点
    band = None
    if args.band and "val_acc" in cols:
        reach = {}
        for thr in (0.9, 0.99):
            for s, a in zip(cols["step"], cols["val_acc"]):
                if a >= thr:
                    reach[thr] = s
                    break
        if 0.9 in reach and 0.99 in reach:
            band = (reach[0.9], reach[0.99])

    if args.dry_run:
        print(f"run        {run_dir.name}")
        print(f"指标列     {len(numeric_cols)} 列可用：{', '.join(numeric_cols)}")
        print(f"本次绘制   {len(drawn)} 列：{', '.join(drawn)}")
        if unused:
            print(f"未绘制     {len(unused)} 列：{', '.join(unused)}"
                  f"   ← 加 --metrics {unused[0]} 可看")
        print(f"横轴       {'log' if args.xlog else 'linear'}"
              + ("" if args.xlog else f"（顿悟点 {grok} 会被压在右侧，加 --xlog 可展开）"
                 if grok else ""))
        print(f"平滑       {args.smooth or '无'}")
        print(f"输出       {outdir / (tag + '.png')}" + (f"  ← {note}" if note else ""))
        emit({"ok": True, "command": "plot", "run_id": run_dir.name, "artifacts": [],
              "result": {"dry_run": True, "drawn": drawn, "unused": unused},
              "error": None})

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4), squeeze=False)
    axes = axes[0]
    step = cols["step"]
    for ax, (title, series, ylog, ylim) in zip(axes, panels):
        if band:
            ax.axvspan(band[0], band[1], color="#e59866", alpha=.22, lw=0,
                       label=f"跃迁 {int(band[0])}–{int(band[1])}")
        for s in series:
            y = ema(cols[s], args.smooth) if args.smooth else cols[s]
            ax.plot(step, y, label=kit.LABELS.get(s, s), lw=1.5)
        ax.set_title(title)
        ax.set_xlabel("训练步数")
        if args.xlog:
            ax.set_xscale("log")
        if ylog:
            ax.set_yscale("log")
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend()
        if grok:
            ax.axvline(grok, ls="--", lw=1.25, c="#7d1a0e", alpha=1.0)
            # 标注放线左侧，避免被线穿过；头顶留一点空再画
            ax.annotate(f"顿悟 {grok}", xy=(grok, ax.get_ylim()[1]),
                        xytext=(-5, -12), textcoords="offset points",
                        fontsize=8, color="#7d1a0e", va="top", ha="right",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  ec="#7d1a0e", lw=.5, alpha=1.0))
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=args.dpi)
    plt.close(fig)

    pipeline = [{"op": "smooth", "params": {"window": args.smooth}}] if args.smooth else []
    if args.xlog:
        pipeline.append({"op": "xlog", "params": {}})
    sidecar = target.with_suffix(".json")
    record = {"run_id": run_dir.name, "figure": str(target), "drawn": drawn,
              "unused": unused, "pipeline": pipeline, "grok_step": grok,
              "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    sidecar.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved {target}")
    if unused:
        print(f"未绘制：{', '.join(unused)}")
    emit({"ok": True, "command": "plot", "run_id": run_dir.name,
          "artifacts": [str(target), str(sidecar)],
          "result": {"drawn": drawn, "unused": unused, "grok_step": grok,
                     "xlog": args.xlog, "smooth": args.smooth},
          "error": None})


if __name__ == "__main__":
    main()
