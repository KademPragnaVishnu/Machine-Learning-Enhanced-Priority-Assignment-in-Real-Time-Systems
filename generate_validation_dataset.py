"""
generate_validation_dataset.py
Creates a validation CSV of independent tasksets for RL evaluation.
Adjust NUM_VAL_SETS and TASKS_PER_SET to your needs.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 123
np.random.seed(RANDOM_SEED)

NUM_VAL_SETS = 1000       # number of tasksets for validation
TASKS_PER_SET = 10
PERIOD_MIN = 20
PERIOD_MAX = 500
D_SLACK_MAX = 300
HI_RATIO_PCT = 40        # percent HI tasks

OUT_CSV = "rtes_qlearning_validation.csv"

def ceil_div(a, b):
    return (a + b - 1) // b

def compute_response_times(C, T, priorities):
    n = len(C)
    R = C.copy().astype(int)
    for i in range(n):
        Ri = int(C[i])
        for _ in range(100):
            interference = 0
            for j in range(n):
                if j == i: continue
                if priorities[j] < priorities[i]:
                    interference += ceil_div(Ri, T[j]) * int(C[j])
            Rnext = int(C[i] + interference)
            if Rnext == Ri: break
            if Rnext > 10**8:
                Ri = Rnext
                break
            Ri = Rnext
        R[i] = Ri
    return R

rows = []
for set_id in range(NUM_VAL_SETS):
    T = np.random.randint(PERIOD_MIN, PERIOD_MAX+1, size=TASKS_PER_SET)
    U_target = float(np.random.uniform(0.2, 1.5))
    parts = np.random.dirichlet(np.ones(TASKS_PER_SET))
    U_per_task = parts * U_target
    C = np.maximum(1, np.round(U_per_task * T).astype(int))
    maxC = np.maximum(1, (0.95 * T).astype(int))
    C = np.minimum(C, maxC)
    D = T + np.random.randint(0, D_SLACK_MAX+1, size=TASKS_PER_SET)
    crit = (np.random.rand(TASKS_PER_SET) < (HI_RATIO_PCT/100.0)).astype(int)
    if crit.sum() == 0:
        crit[np.random.randint(0, TASKS_PER_SET)] = 1
    order_dm = np.argsort(D)
    prio0 = np.empty(TASKS_PER_SET, dtype=int)
    for rank, idx in enumerate(order_dm):
        prio0[idx] = rank + 1

    R_before = compute_response_times(C, T, prio0)
    miss_before = (R_before > D).astype(int)
    set_util = float((C / T).sum())
    set_util_hi = float(((C / T) * (crit==1)).sum())
    slack_before = D - R_before

    for task_idx in range(TASKS_PER_SET):
        rows.append({
            "TaskSet": set_id,
            "TaskID": task_idx,
            "Criticality": int(crit[task_idx]),
            "ExecTime": int(C[task_idx]),
            "Period": int(T[task_idx]),
            "Deadline": int(D[task_idx]),
            "OrigPriority": int(prio0[task_idx]),
            "ResponseBefore": int(R_before[task_idx]),
            "MissBefore": int(miss_before[task_idx]),
            "TaskUtil": float(C[task_idx]/T[task_idx]),
            "SetUtil": set_util,
            "SetUtilHI": set_util_hi,
            "SlackBefore": int(slack_before[task_idx])
        })

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"Wrote validation CSV: {OUT_CSV} ({NUM_VAL_SETS} sets × {TASKS_PER_SET} tasks)")
