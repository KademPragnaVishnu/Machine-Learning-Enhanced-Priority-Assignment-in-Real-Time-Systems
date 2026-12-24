# save as validate_and_save_priorities.py
import numpy as np
import pandas as pd
import json
from pathlib import Path

# ---------- Config ----------
QPATH = Path("qtable.npy")
METAPATH = Path("qmeta.json")
VAL_CSV = Path("rtes_qlearning_validation.csv")
OUT_CSV = Path("validation_with_final_priority.csv")

if not QPATH.exists() or not METAPATH.exists() or not VAL_CSV.exists():
    raise SystemExit("Missing qtable.npy, qmeta.json, or rtes_qlearning_validation.csv. Make sure all exist.")

Q = np.load(QPATH)
meta = json.loads(METAPATH.read_text())
shape = tuple(meta["shape"])
UTOTAL_BINS = meta.get("utotal_bins", [])
UHI_BINS = meta.get("uhi_bins", [])
SLACK_BINS = meta.get("slack_bins", [])

# Try to import helpers from your trainer; if not found define local minimal versions
try:
    from qlearning_scheduler import compute_response_times, apply_action_get_priorities, discretize_state, state_to_index
    print("Imported helpers from qlearning_scheduler.py")
except Exception:
    print("qlearning_scheduler helpers not found — using local versions (should match training code!).")
    from math import ceil
    def ceil_div(a,b): return (a + b - 1)//b

    def compute_response_times(C, T, priorities, dropped_mask=None, max_iters=100):
        n = len(C)
        if dropped_mask is None:
            dropped_mask = np.zeros(n, dtype=bool)
        R = np.array(C, dtype=int)
        for i in range(n):
            if dropped_mask[i]:
                R[i] = 0
                continue
            Ri = int(C[i])
            for _ in range(max_iters):
                interf = 0
                for j in range(n):
                    if j == i or dropped_mask[j]:
                        continue
                    if priorities[j] < priorities[i]:
                        interf += ceil_div(Ri, int(T[j])) * int(C[j])
                Rnext = int(C[i] + interf)
                if Rnext == Ri:
                    break
                if Rnext > 10**8:
                    Ri = Rnext
                    break
                Ri = Rnext
            R[i] = Ri
        return R

    def apply_action_get_priorities(action, deadlines, criticalities):
        n = len(deadlines)
        idx = np.arange(n)
        if action == 0:
            order = np.argsort(deadlines)
            prio = np.empty(n, dtype=int)
            for rank,k in enumerate(order):
                prio[k] = rank+1
            dropped = np.zeros(n, dtype=bool)
        elif action == 1:
            hi_idx = idx[criticalities==1]
            lo_idx = idx[criticalities==0]
            hi_sorted = hi_idx[np.argsort(deadlines[hi_idx])] if len(hi_idx) else np.array([], dtype=int)
            lo_sorted = lo_idx[np.argsort(deadlines[lo_idx])] if len(lo_idx) else np.array([], dtype=int)
            order = np.concatenate([hi_sorted, lo_sorted])
            prio = np.empty(n, dtype=int)
            for rank,k in enumerate(order):
                prio[k] = rank+1
            dropped = np.zeros(n, dtype=bool)
        else:
            hi_idx = idx[criticalities==1]
            hi_sorted = hi_idx[np.argsort(deadlines[hi_idx])] if len(hi_idx) else np.array([], dtype=int)
            prio = np.full(n, -1, dtype=int)
            dropped = (criticalities==0)
            for rank,k in enumerate(hi_sorted):
                prio[k] = rank+1
        return prio, dropped

    def discretize_state(set_util, set_util_hi, slack_min):
        # Use bin arrays from meta if available; else fallback to simple bins
        ut_bins = UTOTAL_BINS if len(UTOTAL_BINS)>0 else [0.6,0.8,1.0,1.2]
        uhi_bins = UHI_BINS if len(UHI_BINS)>0 else [0.2,0.4,0.6,0.8]
        slack_bins = SLACK_BINS if len(SLACK_BINS)>0 else [-1000, 0, 10, 30, 1000]

        ut = set_util
        ut_bin = 0
        for b in ut_bins:
            if ut > b: ut_bin += 1
            else: break

        frac = set_util_hi / (set_util + 1e-9)
        hi_bin = 0
        for b in uhi_bins:
            if frac > b: hi_bin += 1
            else: break

        s = slack_min
        slack_bin = 0
        for b in slack_bins[1:]:
            if s > b: slack_bin += 1
            else: break

        return (ut_bin, hi_bin, slack_bin)

    def state_to_index(state, shape):
        i,j,k = state
        return i * (shape[1]*shape[2]) + j * shape[2] + k

# Load validation CSV grouped by TaskSet
df = pd.read_csv(VAL_CSV)
tasksets = []
for set_id, g in df.groupby("TaskSet"):
    g = g.sort_values("TaskID")
    C = g["ExecTime"].to_numpy(dtype=int)
    T = g["Period"].to_numpy(dtype=int)
    D = g["Deadline"].to_numpy(dtype=int)
    crit = g["Criticality"].to_numpy(dtype=int)
    tasksets.append((int(set_id), C, T, D, crit))

# Iterate and produce per-taskset outputs
records = []
for (set_id, C_init, T_init, D_init, crit_init) in tasksets:
    C = C_init.copy(); T = T_init.copy(); D = D_init.copy(); crit = crit_init.copy()
    # baseline DM for state computation
    prio_dm = np.empty(len(D), dtype=int)
    order_dm = np.argsort(D)
    for rank,k in enumerate(order_dm):
        prio_dm[k] = rank + 1
    R_baseline = compute_response_times(C, T, prio_dm)
    slack_min = int((D - R_baseline).min())
    set_util = float((C / T).sum())
    set_util_hi = float(((C / T) * (crit==1)).sum())

    state = discretize_state(set_util, set_util_hi, slack_min)
    s_idx = state_to_index(state, shape)

    # choose best action (greedy)
    best_action = int(np.argmax(Q[s_idx]))

    # compute final priorities & dropped mask
    final_prio, final_dropped = apply_action_get_priorities(best_action, D, crit)
    # ensure types are numpy arrays
    final_prio = np.array(final_prio, dtype=int)
    final_dropped = np.array(final_dropped, dtype=int)  # 1 if dropped, 0 otherwise

    final_R = compute_response_times(C_init, T_init, final_prio, dropped_mask=(final_dropped==1))
    final_miss = (final_R > D_init).astype(int)

    # counts
    n_hi_missed = int(((final_miss==1) & (crit_init==1)).sum())
    n_lo_missed = int(((final_miss==1) & (crit_init==0)).sum())

    # compute same reward as training (simple version)
    reward = 0.0
    if n_hi_missed == 0:
        reward += 10.0
    else:
        reward += -12.0 * n_hi_missed
    if n_lo_missed:
        reward += -2.0 * n_lo_missed
    reward += -abs(set_util - 0.9) * 1.0
    # (no switch penalty here because this is single-step decision in evaluation)

    # store record (we serialize arrays as strings for CSV)
    records.append({
        "TaskSet": int(set_id),
        "Action": int(best_action),
        "SetUtil": set_util,
        "SetUtilHI": set_util_hi,
        "SlackMin": slack_min,
        "HI_Missed_count": n_hi_missed,
        "LO_Missed_count": n_lo_missed,
        "Reward": reward,
        "FinalPriorities": "[" + ",".join(map(str, final_prio.tolist())) + "]",
        "FinalDropped": "[" + ",".join(map(str, final_dropped.tolist())) + "]",
        "FinalResponses": "[" + ",".join(map(str, final_R.tolist())) + "]",
        "FinalMisses": "[" + ",".join(map(str, final_miss.tolist())) + "]"
    })

# Save per-taskset CSV
out_df = pd.DataFrame(records)
out_df.to_csv(OUT_CSV, index=False)
print("Wrote per-taskset validation with final priority to:", OUT_CSV.resolve())

# Also optionally save per-task expanded file (one row per task with final prio)
detailed_rows = []
for rec in records:
    set_id = rec["TaskSet"]
    prio = json.loads(rec["FinalPriorities"])
    dropped = json.loads(rec["FinalDropped"])
    responses = json.loads(rec["FinalResponses"])
    misses = json.loads(rec["FinalMisses"])
    # but we need original TaskIDs and criticalities: fetch from df
    g = df[df["TaskSet"] == set_id].sort_values("TaskID")
    for i, row in enumerate(g.itertuples()):
        detailed_rows.append({
            "TaskSet": set_id,
            "TaskID": int(row.TaskID),
            "Criticality": int(row.Criticality),
            "ExecTime": int(row.ExecTime),
            "Period": int(row.Period),
            "Deadline": int(row.Deadline),
            "FinalPriority": int(prio[i]),
            "FinalDropped": int(dropped[i]),
            "FinalResponse": int(responses[i]),
            "FinalMiss": int(misses[i])
        })

detailed_df = pd.DataFrame(detailed_rows)
detailed_out = Path("validation_detailed_final_tasks.csv")
detailed_df.to_csv(detailed_out, index=False)
print("Wrote detailed per-task CSV to:", detailed_out.resolve())

# Print quick summary
total_sets = len(records)
sets_with_hi_miss = sum(1 for r in records if r["HI_Missed_count"]>0)
print(f"Validation sets processed: {total_sets}; Sets with any HI miss: {sets_with_hi_miss}")
