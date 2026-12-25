"""fit —— 把一段曲线变成数字（契约 §3.5）。

示例：
    python fit.py runs/<run_id> --series val_acc --form logistic
    python fit.py runs/<run_id> --series val_loss --range 12000,30000 --smooth 50
    python fit.py runs/<run_id> --form segmented          # 找拐点，不预设 S 形

产物：
    runs/<run_id>/analysis/<series>__<form>.json   参数、置信区间、r2、aic、pipeline
    runs/<run_id>/figures/fit_<series>.png          原始点 + 拟合线 + 拐点标注
JSON 里必须带 pipeline，保证图能原样重算（R4）。
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit, least_squares

import kit

plt = kit.style()
CMD = "fit"
FORMS = ["logistic", "segmented"]


def parse_args():
    ap = kit.Parser(add_help=True, command=CMD)
    ap.add_argument("run_dir")
    ap.add_argument("--series", default="val_acc")
    ap.add_argument("--range", dest="rng", default="auto", help="auto 或 a,b")
    ap.add_argument("--form", default="logistic", choices=FORMS)
    ap.add_argument("--smooth", type=int, default=None)
    ap.add_argument("--knots", type=int, default=2, help="segmented 的拐点数")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def ema(v, w):
    if not w or w < 2:
        return np.asarray(v, dtype=float)
    a = 2.0 / (w + 1.0)
    out, prev = [], None
    for x in v:
        prev = x if prev is None else a * x + (1 - a) * prev
        out.append(prev)
    return np.asarray(out, dtype=float)


def pick_range(x, y, rng):
    if rng == "auto":
        m = np.isfinite(y)
        return x[m], y[m], (float(x[m][0]), float(x[m][-1])), "auto=全区间"
    try:
        a, b = [float(t) for t in rng.split(",")]
    except ValueError:
        raise kit.KitError("not_implemented", f"--range 要写成 a,b 或 auto：{rng}")
    m = (x >= a) & (x <= b) & np.isfinite(y)
    if m.sum() < 10:
        raise kit.KitError("range_empty",
                           f"[{a},{b}] 内只有 {int(m.sum())} 个点，至少要 10 个")
    return x[m], y[m], (a, b), f"手写区间 [{a},{b}]"


def fit_logistic(x, y):
    lo, hi = float(np.min(y)), float(np.max(y))
    span = max(hi - lo, 1e-9)
    half = lo + span / 2
    xm = float(x[np.argmin(np.abs(y - half))])
    p0 = [lo, hi, xm, 4.0 / max(x[-1] - x[0], 1)]
    bounds = ([lo - span, lo, x[0], -50.0 / max(x[-1] - x[0], 1)],
              [hi + span, hi + span, x[-1], 50.0 / max(x[-1] - x[0], 1)])

    def f(xx, floor, ceil, t_mid, k):
        kk = np.clip(k, -1e6, 1e6)
        z = np.clip(-kk * (xx - t_mid), -60, 60)
        return floor + (ceil - floor) / (1 + np.exp(z))

    try:
        popt, pcov = curve_fit(f, x, y, p0=p0, bounds=bounds, maxfev=20000)
    except (RuntimeError, ValueError) as e:
        raise kit.KitError("fit_no_converge", f"logistic 拟合失败：{e}")
    perr = np.sqrt(np.clip(np.diag(pcov), 0, None))
    params = {"floor": float(popt[0]), "ceiling": float(popt[1]),
              "t_mid": float(popt[2]), "k": float(popt[3])}
    err = {"floor": float(perr[0]), "ceiling": float(perr[1]),
           "t_mid": float(perr[2]), "k": float(perr[3])}
    ci = {k: [params[k] - 1.96 * err[k], params[k] + 1.96 * err[k]] for k in params}
    yhat = f(x, *popt)
    return params, ci, yhat, 4


def fit_segmented(x, y, knots=2):
    """分段线性。拐点位置先网格粗搜、再用最小二乘精修，避免落到局部最优。"""
    x0, x1 = float(x[0]), float(x[-1])

    def design(bks):
        """给定拐点，模型对 (y0,s0,s1,s2) 是线性的，直接最小二乘。"""
        cols = [np.ones_like(x), x - x0]
        prev = np.zeros_like(x)
        for b in bks:
            cols.append(np.maximum(x - b, 0.0))
        return np.stack(cols, axis=1)

    def sse(bks):
        A = design(bks)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(np.sum((A @ coef - y) ** 2)), coef

    # 粗搜：拐点取自分位数组合，先找 SSE 最小的一对
    cand = np.quantile(x, np.linspace(0.05, 0.95, 19))
    best = None
    for combo in itertools.combinations(cand, knots):
        s, coef = sse(list(combo))
        if best is None or s < best[0]:
            best = (s, list(combo), coef)
    _, bks0, coef0 = best

    def model(p):
        y0, s0 = p[0], p[1]
        out = y0 + s0 * (x - x0)
        prev = s0
        for i in range(knots):
            bk, sk = p[2 + 2 * i], p[3 + 2 * i]
            out = out + (sk - prev) * np.maximum(x - bk, 0.0)
            prev = sk
        return out

    # 精修：以粗搜解为初值放开全部参数
    init = [float(coef0[0]), float(coef0[1])]
    lo = [-np.inf, -np.inf]
    hi = [np.inf, np.inf]
    for i, b in enumerate(bks0):
        init += [float(b), float(coef0[2 + i])]
        lo += [x0 + 1e-6, -np.inf]
        hi += [x1 - 1e-6, np.inf]

    try:
        res = least_squares(lambda p: model(p) - y, init, bounds=(lo, hi), max_nfev=40000)
    except Exception as e:
        raise kit.KitError("fit_no_converge", f"segmented 拟合失败：{e}")
    if not res.success:
        raise kit.KitError("fit_no_converge", f"segmented 未收敛：{res.message}")

    p = res.x
    bks = sorted(float(p[2 + 2 * i]) for i in range(knots))
    if knots >= 2 and (bks[-1] - bks[0]) < 1e-6 * max(1.0, x1):
        raise kit.KitError("fit_no_converge", "两个拐点重合，段数退化了")
    params = {"breakpoints": bks,
              "y0": float(p[0]), "slopes": [float(p[1])] +
              [float(p[3 + 2 * i]) for i in range(knots)]}
    return params, {}, model(p), 2 + 2 * knots


def r2_aic(y, yhat, k):
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    n = len(y)
    aic = n * np.log(ss_res / n + 1e-12) + 2 * k if ss_res > 0 else float("-inf")
    return r2, float(aic)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    rid = run_dir.name
    cols = kit.read_metrics(run_dir)
    series_cols = [c for c in cols if c != "step"]

    if args.list:
        print(f"{rid} 可拟合的序列（{len(series_cols)} 列）：")
        for c in series_cols:
            print(f"  {c:<12} {len(cols[c])} 个点")
        print(f"\n形式：{FORMS}（logistic 出 t_mid/k/floor/ceiling；segmented 出拐点）")
        kit.ok(CMD, rid, [], {"series": series_cols, "forms": FORMS})

    if args.series not in cols:
        raise kit.KitError("unknown_series",
                           f"{rid} 没有 {args.series} 列；可用：{series_cols}")

    x = np.asarray(cols["step"], dtype=float)
    y = ema(cols[args.series], args.smooth)
    x, y, rng_used, rng_note = pick_range(x, y, args.rng)

    pipeline = []
    if args.smooth:
        pipeline.append({"op": "smooth", "params": {"window": args.smooth}})
    pipeline.append({"op": "slice", "params": {"range": [rng_used[0], rng_used[1]]}})

    tag = args.tag or f"{args.series}__{args.form}"
    target_png = kit.no_overwrite(run_dir / "figures" / f"fit_{args.series}_{args.form}.png")
    json_path = run_dir / "analysis" / f"{tag}.json"
    json_path, note = kit.no_overwrite(json_path)

    if args.dry_run:
        print(f"run        {rid}")
        print(f"序列       {args.series}   {len(x)} 点")
        print(f"区间       {rng_note}")
        print(f"形式       {args.form}" + (f"（{args.knots} 个拐点）" if args.form == "segmented" else ""))
        print(f"平滑       {args.smooth or '无'}")
        print(f"产物       {json_path}")
        print(f"           {target_png[0]}" + (f"  ← {target_png[1]}" if target_png[1] else ""))
        kit.ok(CMD, rid, [], {"dry_run": True, "n": int(len(x)), "range": rng_used,
                              "form": args.form, "smooth": args.smooth})

    if args.form == "logistic":
        params, ci, yhat, k = fit_logistic(x, y)
        headline = f"t_mid={params['t_mid']:.0f}  k={params['k']:.3g}"
    else:
        params, ci, yhat, k = fit_segmented(x, y, args.knots)
        headline = "拐点 " + ", ".join(f"{b:.0f}" for b in params["breakpoints"])
    r2, aic = r2_aic(y, yhat, k)

    record = {"run_id": rid, "series": args.series, "form": args.form,
              "step_range": [float(rng_used[0]), float(rng_used[1])], "n_points": int(len(x)),
              "pipeline": pipeline, "params": params, "ci": ci,
              "r2": r2, "aic": aic, "figure": str(target_png[0]),
              "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    kit.write_json(json_path, record)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, y, ".", ms=2, alpha=.22, color="#8fa3b8",
            label=f"{kit.LABELS.get(args.series, args.series)}（原始 {len(x)} 点）")
    ax.plot(x, yhat, "-", lw=2, color="#c0392b",
            label=f"{args.form} 拟合  R²={r2:.4f}")
    if args.form == "logistic":
        ax.axvline(params["t_mid"], ls="--", lw=1.35, color="#1b2631",
                   label=f"t_mid = {params['t_mid']:.0f}")
        ax.axhline(params["floor"], ls=":", lw=1.1, color="#4a5259")
        ax.axhline(params["ceiling"], ls=":", lw=1.1, color="#4a5259")
    else:
        for i, b in enumerate(params["breakpoints"]):
            ax.axvline(b, ls="--", lw=1.35, color=["#1b2631", "#5b2c6f"][i % 2],
                       label=f"拐点 {i+1} = {b:.0f}")
    ax.set_xlabel("训练步数")
    ax.set_ylabel(kit.LABELS.get(args.series, args.series))
    ax.set_title(f"{rid} · {headline}")
    ax.legend()
    fig.tight_layout()
    target_png[0].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target_png[0], dpi=150)
    plt.close(fig)

    print(f"saved {target_png[0]}")
    print(f"saved {json_path}")
    print(f"{headline} | R²={r2:.4f} | AIC={aic:.1f} | n={len(x)}")
    if args.form == "segmented":
        print("提示：segmented 不给区间估计（ci 为空）；要判显著性请换 logistic 或自己 bootstrap")

    kit.ok(CMD, rid, [str(json_path), str(target_png[0])],
           {"params": params, "ci": ci, "r2": r2, "aic": aic,
            "step_range": [float(rng_used[0]), float(rng_used[1])],
            "pipeline": pipeline, "note": note})


if __name__ == "__main__":
    kit.guard(CMD, main)
