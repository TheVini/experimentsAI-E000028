"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/loss.png.
Primary: interaction D = (tern_muon - fp_muon) - (tern_adamw - fp_adamw) on test loss (nats/char); H1: D < 0 (upper limit of the two-sided 95% CI below 0);
a 'meaningful' effect is D <= -0.02. Secondary family (Holm over 4): the four pairwise differences below, Welch t-test, TOST margin 0.02 nats/char."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MARGIN = 0.02
ALPHA = 0.05
ARMS = ["fp_adamw", "fp_muon", "tern_adamw", "tern_muon"]


def load(arm, key="loss"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def welch(a, b):
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()
    se = math.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    p_tost = max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df))
    return {"diff": diff, "ci95": [diff - tc * se, diff + tc * se], "cohens_d": diff / sp, "p_raw": p, "p_tost": p_tost,
            "equivalent": bool(p_tost < ALPHA), "beyond_margin": bool(abs(diff) >= MARGIN)}


def main():
    g = {a: load(a) for a in ARMS}
    out = {"arms": {}, "margin": MARGIN}
    lines = ["# E000028 results", "", "| Arm | n | test loss mean ± std (nats/char) | min | max | train s/run | diverged |", "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        x = g[a]
        out["arms"][a] = {"n": len(x), "mean": float(x.mean()), "std": float(x.std(ddof=1)), "min": float(x.min()), "max": float(x.max()),
                          "sec": float(load(a, "train_seconds").mean()), "diverged": int(load(a, "diverged").sum())}
        lines.append(f"| {a} | {len(x)} | {x.mean():.4f} ± {x.std(ddof=1):.4f} | {x.min():.4f} | {x.max():.4f} | {out['arms'][a]['sec']:.0f} | {out['arms'][a]['diverged']} |")
    # primary: interaction
    D = (g["tern_muon"].mean() - g["fp_muon"].mean()) - (g["tern_adamw"].mean() - g["fp_adamw"].mean())
    vs = [g[a].var(ddof=1) / len(g[a]) for a in ARMS]
    se = math.sqrt(sum(vs))
    df = se**4 / sum(v**2 / (len(g[a]) - 1) for v, a in zip(vs, ARMS))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    p = 2 * stats.t.sf(abs(D / se), df)
    prim = {"D": float(D), "ci95": [float(D - tc * se), float(D + tc * se)], "p": float(p), "df": float(df),
            "h1_supported": bool(D + tc * se < 0), "meaningful": bool(D <= -MARGIN)}
    out["primary"] = prim
    lines += ["", "## Primary: interaction D = (tern_muon − fp_muon) − (tern_adamw − fp_adamw)", "",
              f"D = {D:+.4f} nats/char (95% CI [{prim['ci95'][0]:+.4f}, {prim['ci95'][1]:+.4f}], Welch-Satterthwaite df {df:.1f}, p = {p:.4f}); "
              f"H1 (D < 0, CI upper limit below 0): **{'supported' if prim['h1_supported'] else 'not supported'}**; meaningful (D ≤ −0.02): **{'yes' if prim['meaningful'] else 'no'}**."]
    pairs = {"ternary penalty under AdamW (tern_adamw − fp_adamw)": ("tern_adamw", "fp_adamw"),
             "ternary penalty under Muon (tern_muon − fp_muon)": ("tern_muon", "fp_muon"),
             "Muon vs AdamW, ternary (tern_muon − tern_adamw)": ("tern_muon", "tern_adamw"),
             "Muon vs AdamW, full precision (fp_muon − fp_adamw)": ("fp_muon", "fp_adamw")}
    rows = {k: welch(g[a], g[b]) for k, (a, b) in pairs.items()}
    for (k, r), ph in zip(rows.items(), holm(np.array([r["p_raw"] for r in rows.values()]))):
        r["p_holm"] = float(ph)
        r["verdict"] = ("lower loss" if r["diff"] < 0 else "higher loss") if (r["p_holm"] < ALPHA and r["beyond_margin"]) else ("equivalent" if r["equivalent"] else "inconclusive")
    out["secondary"] = rows
    lines += ["", "## Secondary family (Holm over 4; negative difference = first arm has lower loss)", "", "| Difference | Δ nats/char (95% CI) | Cohen's d | p (Holm) | p (TOST ±0.02) | Verdict |", "|---|---|---|---|---|---|"]
    for k, r in rows.items():
        lines.append(f"| {k} | {r['diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {r['cohens_d']:+.2f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | {r['verdict']} |")
    tune = {}
    for a in ARMS:
        t = [json.loads(p.read_text(encoding="utf-8")) for p in (RES / "tune").glob(f"{a}_trial*.json")]
        tune[a] = {"trials": len(t), "best_val": min(x["loss"] for x in t), "median_val": float(np.median([x["loss"] for x in t])), "diverged": sum(x["diverged"] for x in t)}
    out["tuning"] = tune
    lines += ["", "## Tuning (validation loss over 12 trials)", "", "| Arm | best | median | diverged trials |", "|---|---|---|---|"]
    for a in ARMS:
        lines.append(f"| {a} | {tune[a]['best_val']:.4f} | {tune[a]['median_val']:.4f} | {tune[a]['diverged']} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.boxplot([g[a] for a in ARMS], labels=ARMS); ax.set_ylabel("test loss (nats/char)")
    fig.tight_layout(); fig.savefig(RES / "loss.png", dpi=150)


if __name__ == "__main__":
    main()
