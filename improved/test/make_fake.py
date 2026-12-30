"""Made-up repair records laid out as the paper describes the repair loop (Section 2, Section 4.1, Appendix H).

python3 test/make_fake.py <out folder> <seed>

Writes events.tsv and assignment.tsv (the inputs the chain reads) and truth.tsv (the generator's own TTR of each
window, summed from the segments it drew, never from the timestamps). Sizes as in the paper: 225 H100 and 2,567
TPU windows kept, machines randomized at 50 and 20 percent to HardwareDx. Effects are drawn here and have no
relation to any printed number. Every duration is a whole number of seconds.
"""
import os
import sys

import numpy as np
import pandas as pd

T0 = pd.Timestamp("2026-03-02T00:00:00Z")
WEEKS = 16
PLATFORMS = {  # windows kept, share of machines to HardwareDx, mean windows per machine
    "H100": (225, 0.50, 1.8),
    "TPU": (2567, 0.20, 1.6),
}


def secs(rng, lo_h, hi_h):
    return int(rng.integers(int(lo_h * 3600), int(hi_h * 3600) + 1))


def make(out, seed):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    ev, asg, truth = [], [], []
    wcount = 0
    # weekly volume weights and a treatment effect that drifts by week (so a mean of weekly percents differs)
    vol = rng.gamma(2.0, 1.0, WEEKS)
    vol = vol / vol.sum()
    for pf, (n_keep, share, per_m) in PLATFORMS.items():
        drift = rng.uniform(0.3, 0.9)
        n_unf = int(round(0.03 * n_keep))
        n_all = n_keep + n_unf
        n_mach = int(round(n_all / per_m))
        machines = [f"{pf.lower()}-m{i:05d}" for i in range(n_mach)]
        arm_of = {}
        for m in machines:
            arm_of[m] = "hardwaredx" if rng.random() < share else "rules"
            asg.append({"machine_id": m, "platform": pf, "arm": arm_of[m]})
        unfinished = set(rng.choice(n_all, n_unf, replace=False).tolist())
        for k in range(n_all):
            wcount += 1
            wid = f"w{wcount:06d}"
            m = machines[int(rng.integers(n_mach))]
            arm = arm_of[m]
            week = int(rng.choice(WEEKS, p=vol))
            t = T0 + pd.Timedelta(days=7 * week) + pd.Timedelta(seconds=int(rng.integers(0, 7 * 86400)))
            loop_s = 0  # hours in the loop, install excluded (the truth)
            n_inst = 0
            fallback = False
            rows = [(t, "offline", "")]
            # queue before the first test
            d = secs(rng, 0.5, 6); t += pd.Timedelta(seconds=d); loop_s += d
            lam = 1.4 if pf == "H100" else 1.1
            if arm == "hardwaredx":
                lam = lam * (1.0 - drift * week / (WEEKS - 1))  # learns over the weeks
            n_iter = 1 + int(rng.poisson(max(lam, 0.05)))
            for it in range(n_iter):
                rows.append((t, "test_start", ""))
                d = secs(rng, 3, 12); t += pd.Timedelta(seconds=d); loop_s += d
                rows.append((t, "test_end", ""))
                if it == n_iter - 1:
                    break
                if it >= 3:
                    rows.append((t, "manual_diagnosis", ""))
                    rows.append((t, "diagnosis", "manual"))
                else:
                    sysname = arm
                    if arm == "hardwaredx" and rng.random() < 0.08:
                        sysname = "rules"  # service failure: falls back to rules
                        fallback = True
                    rows.append((t, "diagnosis", sysname))
                wait = (1, 20) if arm == "rules" else (1, 14)
                d = secs(rng, *wait); t += pd.Timedelta(seconds=d); loop_s += d
                rows.append((t, "repair_start", ""))
                d = secs(rng, 0.5, 6); t += pd.Timedelta(seconds=d); loop_s += d
                rows.append((t, "repair_end", ""))
                if rng.random() < 0.10:  # a reinstall inside the loop: excluded from TTR
                    rows.append((t, "install_start", ""))
                    t += pd.Timedelta(seconds=secs(rng, 2, 16))
                    rows.append((t, "install_end", ""))
                    n_inst += 1
                d = secs(rng, 0, 2); t += pd.Timedelta(seconds=d); loop_s += d
            # lag from the passing test to serving
            d = secs(rng, 0.5, 4); t += pd.Timedelta(seconds=d); loop_s += d
            fin = k not in unfinished
            if fin:
                rows.append((t, "return_to_serving", ""))
            for tt, e, sy in rows:
                ev.append({"window_id": wid, "machine_id": m, "platform": pf, "event": e,
                           "time": tt.strftime("%Y-%m-%dT%H:%M:%SZ"), "system": sy})
            truth.append({"window_id": wid, "machine_id": m, "platform": pf, "arm": arm, "week": week,
                          "finished": fin, "ttr_true_hours": loop_s / 3600.0, "n_installs": n_inst,
                          "fallback": fallback})
    evd = pd.DataFrame(ev).sort_values(["time", "window_id"], kind="stable")
    evd.to_csv(os.path.join(out, "events.tsv"), sep="\t", index=False)
    pd.DataFrame(asg).to_csv(os.path.join(out, "assignment.tsv"), sep="\t", index=False)
    pd.DataFrame(truth).to_csv(os.path.join(out, "truth.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    make(sys.argv[1], int(sys.argv[2]))
