"""
evaluate_on_validation.py
Loads qtable.npy and qmeta.json from training, evaluates learned policy
on a separate validation CSV.
"""

import numpy as np
import json
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# You must have these utilities from your trainer available (copy/paste if separate file)
# - compute_response_times
# - apply_action_get_priorities
# - discretize_state
# - state_to_index
# If they are inside qlearning_scheduler.py, import them:
from qlearning_scheduler import compute_response_times, apply_action_get_priorities, discretize_state, state_to_index

# Files
QPATH = Path("qtable.npy")
METAPATH = Path("qmeta.json")
VAL_CSV = Path("rtes_qlearning_validation.csv")   # the validation file you created

if not QPATH.exists() or not METAPATH.exists():
    raise SystemExit("Missing trained Q-table (qtable.npy) or meta (qmeta.json). Run training first.")

if not VAL_CSV.exists():
    raise SystemExit("Validation CSV not found. Generate it first (run generate_validation_dataset.py).")

Q = np.load(QPATH)
meta = json.loads(METAPATH.read_text())
shape = tuple(meta["shape"])

# load validation dataset grouped by TaskSet
df = pd.read_csv(VAL_CSV)
tasksets = []
for set_id, g in df.groupby("TaskSet"):
    g = g.sort_values("TaskID")
    C = g["ExecTime"].to_numpy(dtype=int)
    T = g["Period"].to_numpy(dtype=int)
    D = g["Deadline"].to_numpy(dtype=int)
    crit = g["Criticality"].to_numpy(dtype=int)
    tasksets.append((C, T, D, crit))

def evaluate_policy(Q, shape, tasksets):
    rewards = []
    hi_safe_count = 0
    total_hi = 0
    hi_miss = 0
    lo_miss = 0

    for (C_init, T_init, D_init, crit_init) in tasksets:
        C = C_init.copy(); T = T_init.copy(); D = D_init.copy(); crit = crit_init.copy()
        prev_action = None
        total_reward = 0.0
        # Here we run one short episode (same as training, MAX_STEPS_PER_EPISODE steps)
        for step in range(3):
            # baseline DM for state
            prio_dm = np.empty(len(D), dtype=int)
            order_dm = np.argsort(D)
            for rank, k in enumerate(order_dm):
                prio_dm[k] = rank + 1
            R_baseline = compute_response_times(C, T, prio_dm)
            slack_min = int((D - R_baseline).min())
            set_util = float((C / T).sum())
            set_util_hi = float(((C / T) * (crit==1)).sum())

            s = discretize_state(set_util, set_util_hi, slack_min)
            s_idx = state_to_index(s, shape)
            action = int(np.argmax(Q[s_idx]))

            prio, dropped = apply_action_get_priorities(action, D, crit)
            R_after = compute_response_times(C, T, prio, dropped_mask=dropped)
            missed = (R_after > D).astype(int)
            n_hi_missed = int(((missed==1) & (crit==1)).sum())
            n_lo_missed = int(((missed==1) & (crit==0)).sum())

            # reward (same function used in training)
            # For simplicity: small version of compute_reward:
            reward = 0.0
            if n_hi_missed == 0:
                reward += 10.0
            else:
                reward += -12.0 * n_hi_missed
            if n_lo_missed:
                reward += -2.0 * n_lo_missed
            reward += -abs(set_util - 0.9) * 1.0
            if prev_action is not None and action != prev_action:
                reward += -0.5

            total_reward += reward
            prev_action = action

            # jitter C a bit for next step (as in training)
            jitter = np.random.normal(0, 0.02, size=C.shape)
            jitter_c = np.round(jitter * T).astype(int)
            C = np.maximum(1, C + jitter_c)
            C = np.minimum(C, (0.98 * T).astype(int))

        rewards.append(total_reward)
        # aggregate misses across this taskset (we can measure final step misses)
        # recompute final chosen action outcome to count misses
        # Count hi/lo for reporting
        final_prio, final_dropped = apply_action_get_priorities(int(np.argmax(Q[state_to_index(discretize_state(float((C_init/T_init).sum()), float(((C_init/T_init)*(crit_init==1)).sum()), int((D_init-compute_response_times(C_init,T_init,prio_dm)).min())) , shape)])), D_init, crit_init)
        final_R = compute_response_times(C_init, T_init, final_prio, dropped_mask=final_dropped)
        final_missed = (final_R > D_init).astype(int)
        hi_miss += ((final_missed==1) & (crit_init==1)).sum()
        lo_miss += ((final_missed==1) & (crit_init==0)).sum()
        total_hi += (crit_init==1).sum()
        if ((final_missed==1) & (crit_init==1)).sum() == 0:
            hi_safe_count += 1

    return np.array(rewards), hi_safe_count, total_hi, hi_miss, lo_miss

rewards, hi_safe_count, total_hi, hi_miss, lo_miss = evaluate_policy(Q, shape, tasksets)
print("Validation sets:", len(tasksets))
print("Validation avg reward: ", rewards.mean(), " std:", rewards.std())
print("HI-safe sets (no HI miss):", hi_safe_count, "/", len(tasksets))
print("HI miss rate (per task):", hi_miss / total_hi * 100.0, "%")
print("LO miss rate (per task):", lo_miss / (len(tasksets)*len(tasksets[0][0]) - total_hi) * 100.0, "%")

# plot histogram of validation rewards
import matplotlib.pyplot as plt
plt.figure(figsize=(6,3))
plt.hist(rewards, bins=30, edgecolor='k')
plt.title("Validation reward distribution")
plt.xlabel("Episode reward")
plt.ylabel("Frequency")
plt.show()
