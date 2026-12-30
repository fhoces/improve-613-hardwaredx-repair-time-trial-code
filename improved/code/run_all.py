"""One command for everything:  python3 code/run_all.py <inputs folder> [--out out] [--settings code/settings.json]
                                     [--targets test/targets.tsv] [--made-up]

The inputs folder must hold events.tsv and assignment.tsv (layout in inputs/README.txt), and may hold columns.tsv.
Writes <out>/main.tsv (one row per platform), <out>/checks.txt and, with --made-up only, <out>/windows.tsv.
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain  # noqa: E402


def match(ours, target, digits):
    """Frozen match rule: within 4 percent and same direction, and rounds to the printed digits."""
    band = abs(ours - target) <= 0.04 * abs(target) and (ours > 0) == (target > 0)
    rounds = round(ours, digits) == round(target, digits)
    return band and rounds


def second_route(w, s, p):
    """The reduction again, from sums of the window table (a second computation, not a copy)."""
    g = w[w["platform"] == p]
    sums = g.groupby("arm")["ttr_hours"].agg(["sum", "count"])
    m_t = sums.loc[s["treatment_arm"], "sum"] / sums.loc[s["treatment_arm"], "count"]
    m_c = sums.loc[s["control_arm"], "sum"] / sums.loc[s["control_arm"], "count"]
    return 100.0 * (1.0 - m_t / m_c) if s["reduction_base"] == "control" else 100.0 * (m_c / m_t - 1.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default="out")
    ap.add_argument("--settings", default=os.path.join(HERE, "settings.json"))
    ap.add_argument("--targets", default=None)
    ap.add_argument("--made-up", action="store_true", help="the inputs are made-up files")
    a = ap.parse_args(argv)

    ev_path = os.path.join(a.inputs, "events.tsv")
    as_path = os.path.join(a.inputs, "assignment.tsv")
    for pth in (ev_path, as_path):
        if not os.path.exists(pth):
            sys.exit(f"STOP: input missing: {pth}")
    cm = os.path.join(a.inputs, "columns.tsv")
    s = chain.load_settings(a.settings)
    try:
        wt, w, res = chain.run(ev_path, as_path, s, cm if os.path.exists(cm) else None)
    except chain.Stop as e:
        sys.exit(f"STOP: {e}")

    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "main.tsv"), sep="\t", index=False, float_format="%.6f")
    if a.made_up:
        wt.to_csv(os.path.join(a.out, "windows.tsv"), sep="\t", index=False)

    lines = []
    if a.made_up:
        lines.append("MADE-UP FILES: no number below is a number of the study.")
    lines.append(f"windows in the event file: {len(wt)}; kept: {len(w)}; unfinished: {int((~wt['finished']).sum())}; "
                 f"with fallback to rules: {int(wt['fallback'].sum())}")
    for _, r in res.iterrows():
        r2 = second_route(w, s, r["platform"])
        ok = abs(r2 - r["reduction_pct"]) < 5e-6
        lines.append(f"{r['platform']}: reduction {r['reduction_pct']:.6f} vs second route {r2:.6f}: "
                     f"{'passed' if ok else 'FAILED'}")
    if a.targets:
        import pandas as pd
        t = pd.read_csv(a.targets, sep="\t")
        for _, tr in t.iterrows():
            row = res[res["platform"] == tr["platform"]]
            if row.empty:
                lines.append(f"{tr['platform']} {tr['measure']}: no result")
                continue
            ours = float(row.iloc[0][tr["measure"]])
            tgt = float(tr["target"])
            dg = int(tr["digits"])
            if tr["measure"] == "n_windows":
                ok = ours == tgt
            else:
                ok = match(ours, tgt, dg)
            tag = "passed" if ok else "failed"
            if a.made_up:
                tag += " (made-up files: not a check of the study)"
            lines.append(f"{tr['platform']} {tr['measure']}: ours {ours:.{max(dg, 0)}f} vs printed {tgt} "
                         f"({tr['place']}): {tag}")
    with open(os.path.join(a.out, "checks.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
