"""Tests on made-up files: python3 test/run_tests.py <work folder for made-up files>

1. For three seeds, the chain must give the generator's truth (computed here, apart from the chain, from truth.tsv):
   window counts, mean TTR by arm, percent reduction and its standard error, each less than 0.000005 apart.
2. Planted errors (a to f of log/frozen.txt and two input faults) must each FAIL test 1 or stop the run.
3. The switches that select windows (trial period, fallback windows, install windows) against the truth
   restricted the same way (added at the second check, 29 December 2026).
4. The decision rule of Section 3.8 on a made-up plan.
Writes the results to stdout; the caller saves them in out/tests.txt.
"""
import copy
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)
import chain  # noqa: E402
import decide  # noqa: E402
import make_fake  # noqa: E402

TOL = 5e-6
SETTINGS = chain.load_settings(os.path.join(ROOT, "code", "settings.json"))


def expected(truth):
    """Independent computation from the generator's truth: finished windows, each platform alone."""
    t = truth[truth["finished"]]
    out = {}
    for pf, g in t.groupby("platform"):
        a = g.loc[g["arm"] == "hardwaredx", "ttr_true_hours"].to_numpy()
        b = g.loc[g["arm"] == "rules", "ttr_true_hours"].to_numpy()
        ma, mb = a.mean(), b.mean()
        sa, sb = a.std(ddof=1) / math.sqrt(len(a)), b.std(ddof=1) / math.sqrt(len(b))
        red = 100 * (mb - ma) / mb
        se = 100 * (ma / mb) * math.hypot(sa / ma, sb / mb)
        out[pf] = {"n_windows": len(g), "mean_ttr_treatment": ma, "mean_ttr_control": mb,
                   "reduction_pct": red, "se_reduction_pct": se}
    return out


def compare(res, exp):
    """Returns (ok, worst gap, text)."""
    worst, bad = 0.0, []
    for pf, e in exp.items():
        r = res[res["platform"] == pf]
        if r.empty:
            return False, float("inf"), f"{pf} missing"
        r = r.iloc[0]
        for k, v in e.items():
            gap = abs(float(r[k]) - v)
            worst = max(worst, gap)
            if gap >= TOL:
                bad.append(f"{pf} {k}: {float(r[k]):.6f} vs {v:.6f}")
    return not bad, worst, "; ".join(bad[:3])


def key_gap(res, exp, key):
    """Largest gap in one measure over the platforms (a planted error must move the measure itself)."""
    return max(abs(float(res[res["platform"] == pf].iloc[0][key]) - e[key]) for pf, e in exp.items())


def run_chain(d, s):
    _, _, res = chain.run(os.path.join(d, "events.tsv"), os.path.join(d, "assignment.tsv"), s)
    return res


# ---------- planted errors -------------------------------------------------------------------------------------
def planted_both_arms():
    """a. arm taken per diagnosis from the system column: a window with a fallback is counted in both arms."""
    orig = chain.arm_of_windows

    def wrong(ev, asg):
        base = orig(ev, asg)
        d = ev[(ev["event"] == "diagnosis") & ev["system"].isin(["hardwaredx", "rules"])]
        d = d[["window_id", "system"]].drop_duplicates().rename(columns={"system": "arm"})
        extra = base.drop(columns="arm").merge(d, on="window_id")
        return pd.concat([base, extra]).drop_duplicates(["window_id", "arm"])
    return "arm_of_windows", wrong


def planted_pooled():
    """d. GPU and TPU pooled."""
    def wrong(w, s):
        return [(p, w) for p in s["platforms"]]
    return "platform_groups", wrong


def planted_weekly_mean_of_percents():
    """e. a mean of weekly percentages in place of a percent of means."""
    orig = chain.estimate

    def wrong(w, s):
        res = orig(w, s)
        w = w.copy()
        w["week"] = ((w["start"] - w["start"].min()).dt.days // 7)
        for i, r in res.iterrows():
            g = w[w["platform"] == r["platform"]]
            reds = []
            for _, gw in g.groupby("week"):
                t = gw.loc[gw["arm"] == s["treatment_arm"], "ttr_hours"]
                c = gw.loc[gw["arm"] == s["control_arm"], "ttr_hours"]
                if len(t) and len(c):
                    reds.append(100 * (1 - t.mean() / c.mean()))
            res.loc[i, "reduction_pct"] = float(np.mean(reds))
        return res
    return "estimate", wrong


SETTING_ERRORS = [
    ("b1 downtime from the wrong start event (test_start)", {"start_event": "test_start"}),
    ("b2 downtime to the wrong end event (last repair_end)", {"end_event": "last_repair_end"}),
    ("b3 downtime to the wrong end event (last test_end)", {"end_event": "last_test_end"}),
    ("c  install time not excluded", {"install_exclusion": "none"}),
    ("f1 standard deviation with n in place of n-1", {"sd_ddof": 0}),
    ("f2 standard error of the treatment mean alone", {"se_method": "treatment_only"}),
    ("-- reduction against the treatment mean", {"reduction_base": "treatment"}),
    ("-- windows with a fallback left out", {"fallback_windows": "exclude"}),
    ("-- standard error of the difference of means over the rules mean", {"se_method": "difference_over_control"}),
]
PATCH_ERRORS = [
    ("a  a repair counted in both arms", planted_both_arms),
    ("d  GPU and TPU pooled", planted_pooled),
    ("e  mean of weekly percentages", planted_weekly_mean_of_percents),
]


def input_faults(src, work):
    """Faulty inputs that must stop the run."""
    out = []
    ev = pd.read_csv(os.path.join(src, "events.tsv"), sep="\t", dtype=str, keep_default_na=False)
    asg = pd.read_csv(os.path.join(src, "assignment.tsv"), sep="\t", dtype=str, keep_default_na=False)
    cases = {}
    # g1: one window's events copied under a machine of the other arm (same window id in both arms)
    w0 = ev["window_id"].iloc[0]
    m0 = ev.loc[ev["window_id"] == w0, "machine_id"].iloc[0]
    pf0 = ev.loc[ev["window_id"] == w0, "platform"].iloc[0]
    arm0 = asg.loc[asg["machine_id"] == m0, "arm"].iloc[0]
    other = asg[(asg["platform"] == pf0) & (asg["arm"] != arm0)]["machine_id"].iloc[0]
    dup = ev[ev["window_id"] == w0].copy()
    dup["machine_id"] = other
    cases["g1 a window in both arms"] = (pd.concat([ev, dup]), asg)
    # g2: a machine listed in both arms
    row = asg.iloc[[0]].copy()
    row["arm"] = "rules" if row["arm"].iloc[0] == "hardwaredx" else "hardwaredx"
    cases["g2 a machine in both arms"] = (ev, pd.concat([asg, row]))
    # g3: a window with no start event
    cases["g3 a window with no offline event"] = (ev[~((ev["window_id"] == w0) & (ev["event"] == "offline"))], asg)
    for name, (e, a) in cases.items():
        d = os.path.join(work, "fault")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        e.to_csv(os.path.join(d, "events.tsv"), sep="\t", index=False)
        a.to_csv(os.path.join(d, "assignment.tsv"), sep="\t", index=False)
        try:
            run_chain(d, SETTINGS)
            out.append((name, False, "ran without a stop"))
        except chain.Stop as ex:
            out.append((name, True, f"stopped: {ex}"))
    return out


def switch_tests(d):
    """Added at the second check (29 December 2026): the switches that select windows, each against the truth.

    A trial period of whole weeks (a window's start lies in the week the generator drew for it), windows with a
    fallback left out, windows with an install left out. Each must give the truth restricted the same way."""
    truth = pd.read_csv(os.path.join(d, "truth.tsv"), sep="\t")
    k0, k1 = 4, 11
    t_start = make_fake.T0 + pd.Timedelta(days=7 * k0)
    t_end = make_fake.T0 + pd.Timedelta(days=7 * k1)
    cases = [
        ("trial period of weeks 4 to 10 (filter on the window's start)",
         {"trial_start": t_start.strftime("%Y-%m-%dT%H:%M:%SZ"), "trial_end": t_end.strftime("%Y-%m-%dT%H:%M:%SZ")},
         truth[(truth["week"] >= k0) & (truth["week"] < k1)]),
        ("windows with a fallback to rules left out", {"fallback_windows": "exclude"}, truth[~truth["fallback"]]),
        ("windows with an install left out", {"install_exclusion": "drop_window"}, truth[truth["n_installs"] == 0]),
    ]
    out = []
    for name, over, sub in cases:
        s = copy.deepcopy(SETTINGS)
        s.update(over)
        ok, worst, txt = compare(run_chain(d, s), expected(sub))
        out.append((name, ok, f"largest gap {worst:.2e}" + ("" if ok else "; " + txt)))
    return out


def test_decide(work):
    plans_path = os.path.join(work, "made-up-plans.tsv")
    pd.DataFrame({"component_type": ["X", "X", "X", "Y"], "step": [1, 2, 3, 1],
                  "action": ["act1", "act2", "act3", "actY"]}).to_csv(plans_path, sep="\t", index=False)
    plans = decide.load_plans(plans_path)
    ctype = {"c1": "X", "c2": "Y", "c3": "X", "c4": "Z"}
    got = decide.prescribe({"c1": 0.7, "c2": 0.5, "c3": 0.51, "c4": 0.9}, ctype, {"c1": ["act1"], "c3": []}, plans)
    want = [("c1", "act2"), ("c3", "act1"), ("c4", None)]
    ok1 = got == want
    got2 = decide.prescribe({"c1": 0.7}, ctype, {"c1": ["act1", "act2", "act3"]}, plans)
    ok2 = got2 == [("c1", None)]
    return ok1 and ok2, f"{got} / {got2}"


def main(work):
    lines, all_ok = [], True
    seeds = [1, 2, 3]
    for sd in seeds:
        d = os.path.join(work, f"fake{sd}")
        make_fake.make(d, sd)
    # 1. the chain against the truth
    for sd in seeds:
        d = os.path.join(work, f"fake{sd}")
        exp = expected(pd.read_csv(os.path.join(d, "truth.tsv"), sep="\t"))
        ok, worst, txt = compare(run_chain(d, SETTINGS), exp)
        all_ok &= ok
        lines.append(f"seed {sd}: chain vs truth, largest gap {worst:.2e}: {'passed' if ok else 'FAILED ' + txt}")
    # 2. planted errors on seed 1 (and 2): must fail
    d = os.path.join(work, "fake1")
    exp = expected(pd.read_csv(os.path.join(d, "truth.tsv"), sep="\t"))
    for name, over in SETTING_ERRORS:
        s = copy.deepcopy(SETTINGS)
        s.update(over)
        res = run_chain(d, s)
        ok, worst, txt = compare(res, exp)
        key = "se_reduction_pct" if (name.startswith("f") or "standard error" in name) else "reduction_pct"
        gk = key_gap(res, exp, key)
        caught = (not ok) and gk >= TOL
        if not name.startswith("--"):
            all_ok &= caught
        lines.append(f"planted {name}: {'caught' if caught else 'NOT CAUGHT'} (largest gap {worst:.4f}; "
                     f"largest gap in {key} {gk:.4f})")
    for name, maker in PATCH_ERRORS:
        attr, fn = maker()
        orig = getattr(chain, attr)
        setattr(chain, attr, fn)
        try:
            try:
                res = run_chain(d, SETTINGS)
                ok, worst, txt = compare(res, exp)
                gk = key_gap(res, exp, "reduction_pct")
                caught, note = (not ok) and gk >= TOL, f"largest gap {worst:.4f}; in reduction_pct {gk:.4f}"
            except chain.Stop as ex:
                caught, note = True, f"stopped: {ex}"
        finally:
            setattr(chain, attr, orig)
        all_ok &= caught
        lines.append(f"planted {name}: {'caught' if caught else 'NOT CAUGHT'} ({note})")
    for name, caught, note in input_faults(d, work):
        all_ok &= caught
        lines.append(f"planted {name}: {'caught' if caught else 'NOT CAUGHT'} ({note})")
    for name, ok, note in switch_tests(d):
        all_ok &= ok
        lines.append(f"switch {name}: chain vs truth: {'passed' if ok else 'FAILED'} ({note})")
    ok, txt = test_decide(work)
    all_ok &= ok
    lines.append(f"decision rule (threshold strictly above 0.5, next untried action): {'passed' if ok else 'FAILED ' + txt}")
    lines.append("ALL PASSED" if all_ok else "SOME FAILED")
    print("\n".join(lines))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "test", "work")))
