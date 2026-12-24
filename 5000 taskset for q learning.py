"""
Generate Q-Learning-ready taskset dataset
-----------------------------------------
Creates 5000 tasksets, each containing 10 tasks.
Each row represents one task with scheduling parameters.
"""

import numpy as np
import pandas as pd

# ----------------------------- Configuration -----------------------------
NUM_TASKSETS = 5000
TASKS_PER_SET = 10

PERIOD_MIN = 20
PERIOD_MAX = 500
D_SLACK_MAX = 300         # Deadline = Period + [0..D_SLACK_MAX]
HI_RATIO_PCT = 40         # % of tasks that are high criticality
UTIL_TARGET_RANGE = (0.2, 1.5)  # Allow both schedulable and overloaded
RANDOM_SEED = 42
OUTPUT_CSV = "rtes_qlearning_dataset.csv"

np.random.seed(RANDOM_SEED)

# ----------------------------- Helper functions -----------------------------
def ceil_div(a, b):
    return (a + b - 1) // b

def compute_response_times(C, T, priorities):
    """
    Perform basic fixed-priority Response Time Analysis (RTA)
    """
    n = len(C)
    R = C.copy().astype(int)
    for i in range(n):
        Ri = int(C[i])
        for _ in range(100):  # iterate until convergence
            interference = 0
            for j in range(n):
                if j == i:
                    continue
                if priorities[j] < priorities[i]:  # j has higher priority
                    interference += ceil_div(Ri, T[j]) * int(C[j])
            Rnext = int(C[i] + interference)
            if Rnext == Ri:
                break
            if Rnext > 10**6:
                Ri = Rnext
                break
            Ri = Rnext
        R[i] = Ri
    return R

# ----------------------------- Main generation loop -----------------------------
rows = []
for set_id in range(NUM_TASKSETS):

    # Random task parameters
    T = np.random.randint(PERIOD_MIN, PERIOD_MAX + 1, size=TASKS_PER_SET)

    # Random total utilization target between 0.2–1.5
    U_target = np.random.uniform(*UTIL_TARGET_RANGE)
    parts = np.random.dirichlet(np.ones(TASKS_PER_SET))
    U_per_task = parts * U_target

    # Execution times
    C = np.maximum(1, np.round(U_per_task * T).astype(int))
    maxC = np.maximum(1, (0.95 * T).astype(int))
    C = np.minimum(C, maxC)

    # Actual utilization per task
    U_actual = C / T.astype(float)

    # Deadlines = Period + random slack
    D = T + np.random.randint(0, D_SLACK_MAX + 1, size=TASKS_PER_SET)

    # Criticality (0 = LO, 1 = HI)
    crit = (np.random.rand(TASKS_PER_SET) < (HI_RATIO_PCT / 100.0)).astype(int)
    if crit.sum() == 0:
        crit[np.random.randint(0, TASKS_PER_SET)] = 1

    # Deadline Monotonic priorities (shorter D → higher priority)
    order_dm = np.argsort(D)
    prio = np.empty(TASKS_PER_SET, dtype=int)
    for rank, idx in enumerate(order_dm):
        prio[idx] = rank + 1

    # Response times (RTA)
    R_before = compute_response_times(C, T, prio)
    miss_before = (R_before > D).astype(int)

    # Utilization metrics
    set_util = float(np.sum(C / T))
    set_util_hi = float(np.sum((C / T) * (crit == 1)))

    # Slack
    slack_before = D - R_before

    # Append rows
    for task_id in range(TASKS_PER_SET):
        rows.append({
            "TaskSet": set_id,
            "TaskID": task_id,
            "Criticality": int(crit[task_id]),
            "ExecTime": int(C[task_id]),
            "Period": int(T[task_id]),
            "Deadline": int(D[task_id]),
            "OrigPriority": int(prio[task_id]),
            "ResponseBefore": int(R_before[task_id]),
            "MissBefore": int(miss_before[task_id]),
            "TaskUtil": float(U_actual[task_id]),
            "SetUtil": set_util,
            "SetUtilHI": set_util_hi,
            "SlackBefore": int(slack_before[task_id])
        })

# ----------------------------- Save and display -----------------------------
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ Generated {len(df)} rows ({NUM_TASKSETS} sets × {TASKS_PER_SET} tasks)")
print(f"📁 File saved as: {OUTPUT_CSV}")
print("\nSample preview:")
print(df.head(10))
