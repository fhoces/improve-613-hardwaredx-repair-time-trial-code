"""From repair-window event records to the percent fall in mean time to repair (TTR), by platform.

Written from the paper (Section 4.1, Appendix H). The paper's records are private: this code has run only on
made-up files. Every open choice is a switch in settings.json (see out/choices.tsv for its place in the paper).

Steps:
  1. load_events / load_assignment  read the two files, rename columns by the column map
  2. validate                       stop on a window in two machines or arms, a machine in both arms, and so on
  3. window_table                   one row per repair window: start, end, install hours, TTR in hours, arm
  4. select_windows                 trial period, unfinished windows, fallback windows
  5. estimate                       mean TTR by arm, percent reduction, standard error, for each platform
"""
import json
import math

import numpy as np
import pandas as pd

EVENTS_COLS = ["window_id", "machine_id", "platform", "event", "time", "system"]
ASSIGN_COLS = ["machine_id", "platform", "arm"]


class Stop(Exception):
    """A check failed: the run stops with a clear message."""


def load_settings(path):
    with open(path) as f:
        s = json.load(f)
    return {k: v for k, v in s.items() if not k.startswith("_")}


def load_column_map(path):
    if path is None:
        return {}
    m = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    return {r["their_name"]: r["our_name"] for _, r in m.iterrows() if r["their_name"]}


def _read(path, cols, colmap):
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    df = df.rename(columns=colmap)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise Stop(f"{path}: missing columns {missing} (set them in the column map)")
    return df[cols].copy()


def load_events(path, colmap):
    ev = _read(path, EVENTS_COLS, colmap)
    ev["time"] = pd.to_datetime(ev["time"], utc=True, errors="raise")
    return ev


def load_assignment(path, colmap):
    return _read(path, ASSIGN_COLS, colmap)


def validate(ev, asg, s):
    """Checks that stop the run (frozen choice 12)."""
    arms = {s["treatment_arm"], s["control_arm"]}
    bad_arm = set(asg["arm"]) - arms
    if bad_arm:
        raise Stop(f"assignment: unknown arms {sorted(bad_arm)}")
    per_machine = asg.groupby("machine_id")["arm"].nunique()
    if (per_machine > 1).any():
        raise Stop(f"machine in both arms: {list(per_machine[per_machine > 1].index[:5])}")
    if asg["machine_id"].duplicated().any():
        raise Stop("assignment: a machine is listed twice")
    for col in ("machine_id", "platform"):
        k = ev.groupby("window_id")[col].nunique()
        if (k > 1).any():
            raise Stop(f"window in more than one {col}: {list(k[k > 1].index[:5])}")
    unknown = set(ev["machine_id"]) - set(asg["machine_id"])
    if unknown:
        raise Stop(f"{len(unknown)} machines of the event file have no arm in the assignment file")
    bad_pf = (set(ev["platform"]) | set(asg["platform"])) - set(s["platforms"])
    if bad_pf:
        raise Stop(f"platforms not in the settings: {sorted(bad_pf)}")
    m = ev[["machine_id", "platform"]].drop_duplicates().merge(asg, on="machine_id", suffixes=("", "_asg"))
    if (m["platform"] != m["platform_asg"]).any():
        raise Stop("a machine has one platform in the events and another in the assignment")


def _install_hours(g, start, end):
    """Hours of install inside [start, end]: pairs install_start with the next install_end."""
    st = sorted(g.loc[g["event"] == "install_start", "time"])
    en = sorted(g.loc[g["event"] == "install_end", "time"])
    if len(st) != len(en):
        raise Stop(f"window {g.name}: {len(st)} install starts and {len(en)} install ends")
    total = 0.0
    for a, b in zip(st, en):
        if b < a:
            raise Stop(f"window {g.name}: install ends before it starts")
        lo, hi = max(a, start), min(b, end) if end is not pd.NaT else b
        if hi > lo:
            total += (hi - lo).total_seconds() / 3600.0
    return total


def arm_of_windows(ev, asg):
    """Arm of each window = arm of its machine (intention to treat, frozen choice 4)."""
    w = ev[["window_id", "machine_id", "platform"]].drop_duplicates()
    return w.merge(asg[["machine_id", "arm"]], on="machine_id", how="left")


def window_table(ev, asg, s):
    """One row per window, with TTR in hours (frozen choices 1, 2, 3)."""
    end_map = {"return_to_serving": "return_to_serving", "last_test_end": "test_end",
               "last_repair_end": "repair_end"}  # the last two: diagnostics only
    if s["end_event"] not in end_map:
        raise Stop(f"end_event {s['end_event']} not known")
    end_ev = end_map[s["end_event"]]
    rows = []
    for wid, g in ev.groupby("window_id", sort=True):
        starts = g.loc[g["event"] == s["start_event"], "time"]
        if starts.empty:
            raise Stop(f"window {wid}: no {s['start_event']} event")
        start = starts.min()
        ends = g.loc[g["event"] == end_ev, "time"]
        end = ends.max() if not ends.empty else pd.NaT
        if end is not pd.NaT and end < start:
            raise Stop(f"window {wid}: end before start")
        g = g.copy()
        g.name = wid
        inst = _install_hours(g, start, end)
        diag = g.loc[g["event"] == "diagnosis", "system"]
        rows.append({"window_id": wid, "start": start, "end": end, "install_hours": inst,
                     "n_installs": int((g["event"] == "install_start").sum()),
                     "diag_systems": ",".join(sorted(set(diag))),
                     "manual": bool((g["event"] == "manual_diagnosis").any())})
    wt = pd.DataFrame(rows)
    wt = wt.merge(arm_of_windows(ev, asg), on="window_id", how="left")
    if wt["window_id"].duplicated().any() or wt["arm"].isna().any():
        raise Stop("a window is counted in more than one arm, or has no arm")
    wt["finished"] = wt["end"].notna()
    gross = (wt["end"] - wt["start"]).dt.total_seconds() / 3600.0
    if s["install_exclusion"] == "subtract":
        wt["ttr_hours"] = gross - wt["install_hours"]
    elif s["install_exclusion"] in ("none", "drop_window"):
        wt["ttr_hours"] = gross
    else:
        raise Stop(f"install_exclusion {s['install_exclusion']} not known")
    if (wt["ttr_hours"] < 0).any():
        raise Stop("negative TTR after install exclusion")
    wt["ttr_hours"] = wt["ttr_hours"] / float(s["time_unit_hours"])
    # fallback: a treatment-arm window where a diagnosis was made by the rules system (service failure)
    wt["fallback"] = (wt["arm"] == s["treatment_arm"]) & wt["diag_systems"].str.contains(s["control_arm"])
    return wt


def select_windows(wt, s):
    """Trial period, unfinished windows, fallback windows, install windows (frozen choices 3 to 6)."""
    w = wt.copy()
    if s["trial_start"]:
        w = w[w["start"] >= pd.Timestamp(s["trial_start"], tz="UTC")]
    if s["trial_end"]:
        w = w[w["start"] < pd.Timestamp(s["trial_end"], tz="UTC")]
    if s["unfinished"] == "drop":
        w = w[w["finished"]]
    elif s["unfinished"] == "censor":
        if not s["trial_end"]:
            raise Stop("unfinished = censor needs trial_end")
        cut = pd.Timestamp(s["trial_end"], tz="UTC")
        miss = ~w["finished"]
        w.loc[miss, "ttr_hours"] = ((cut - w.loc[miss, "start"]).dt.total_seconds() / 3600.0
                                    - w.loc[miss, "install_hours"]) / float(s["time_unit_hours"])
    else:
        raise Stop(f"unfinished {s['unfinished']} not known")
    if s["fallback_windows"] == "exclude":
        w = w[~w["fallback"]]
    elif s["fallback_windows"] != "keep":
        raise Stop(f"fallback_windows {s['fallback_windows']} not known")
    if s["install_exclusion"] == "drop_window":
        w = w[w["n_installs"] == 0]
    return w


def platform_groups(w, s):
    """Each platform alone (frozen choice 7)."""
    return [(p, w[w["platform"] == p]) for p in s["platforms"]]


def mean_and_se(x, ddof):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = x.mean()
    sd = x.std(ddof=ddof)
    return n, m, sd, sd / math.sqrt(n)


def reduction(m_t, m_c, se_t, se_c, s):
    """Percent fall of the mean (frozen choices 8 and 9)."""
    if s["reduction_base"] == "control":
        r = 100.0 * (1.0 - m_t / m_c)
    elif s["reduction_base"] == "treatment":
        r = 100.0 * (m_c / m_t - 1.0)
    else:
        raise Stop(f"reduction_base {s['reduction_base']} not known")
    ratio = m_t / m_c
    if s["se_method"] == "delta":
        se = 100.0 * ratio * math.sqrt((se_t / m_t) ** 2 + (se_c / m_c) ** 2)
    elif s["se_method"] == "treatment_only":
        se = 100.0 * se_t / m_c
    elif s["se_method"] == "difference_over_control":  # added at the second check, 29 December 2026
        se = 100.0 * math.sqrt(se_t ** 2 + se_c ** 2) / m_c
    else:
        raise Stop(f"se_method {s['se_method']} not known")
    return r, se


def estimate(w, s):
    out = []
    for p, g in platform_groups(w, s):
        t = g[g["arm"] == s["treatment_arm"]]["ttr_hours"]
        c = g[g["arm"] == s["control_arm"]]["ttr_hours"]
        if len(t) < 2 or len(c) < 2:
            raise Stop(f"platform {p}: fewer than two windows in an arm")
        n_t, m_t, sd_t, se_t = mean_and_se(t, s["sd_ddof"])
        n_c, m_c, sd_c, se_c = mean_and_se(c, s["sd_ddof"])
        r, se = reduction(m_t, m_c, se_t, se_c, s)
        out.append({"platform": p, "n_windows": n_t + n_c, "n_treatment": n_t, "n_control": n_c,
                    "mean_ttr_treatment": m_t, "mean_ttr_control": m_c,
                    "se_mean_treatment": se_t, "se_mean_control": se_c,
                    "reduction_pct": r, "se_reduction_pct": se})
    return pd.DataFrame(out)


def run(events_path, assign_path, settings, colmap_path=None):
    colmap = load_column_map(colmap_path)
    ev = load_events(events_path, colmap)
    asg = load_assignment(assign_path, colmap)
    validate(ev, asg, settings)
    wt = window_table(ev, asg, settings)
    w = select_windows(wt, settings)
    return wt, w, estimate(w, settings)
