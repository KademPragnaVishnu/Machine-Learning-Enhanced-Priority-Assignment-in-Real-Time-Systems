#!/usr/bin/env python3
import csv
import math
import random
from dataclasses import dataclass, asdict
from typing import List, Tuple

# -----------------------------
# Config (tweak as you like)
# -----------------------------
NUM_TASKS = 5
NUM_TASKSETS = 1000
RANDOM_SEED = 42

# Time units are abstract; treat them as ms if you want
PERIOD_MIN = 50
PERIOD_MAX = 250
C_MIN = 5
C_MAX = 120
D_SLACK_MAX = 150          # extra deadline over period (0..D_SLACK_MAX)
HI_RATIO_PCT = 40          # ~% tasks labeled HI

# Optional realism clamp: C <= 0.8 * T
CAP_EXEC_FRACTION_OF_T = 0.8

# CSV output path
OUTPUT_CSV = "rtes_task_dataset_criticality.csv"


@dataclass
class Task:
    TaskSet: int
    TaskID: int
    Criticality: int   # 1=HI, 0=LO
    ExecTime: int      # C
    Period: int        # T
    Deadline: int      # D

    OrigPriority: int = 0
    RescuePriority: int = 0
    ResponseBefore: int = 0
    MissBefore: int = 0
    ResponseAfter: int = 0
    MissAfter: int = 0
    Dropped: int = 0
    TaskUtilPct: int = 0
    SetUtilPct: int = 0
    SetUtilPctHI: int = 0
    Mode: int = 0      # 0=no rescue, 1=reprioritized, 2=HI-only


# -----------------------------
# Helper functions
# -----------------------------

def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b

def dm_order(tasks: List[Task]) -> List[int]:
    """Return task indices sorted by increasing deadline (DM)."""
    return sorted(range(len(tasks)), key=lambda i: tasks[i].Deadline)

def by_crit_then_deadline(tasks: List[Task]) -> List[int]:
    """HI first (crit=1), then by increasing deadline."""
    return sorted(range(len(tasks)), key=lambda i: (-tasks[i].Criticality, tasks[i].Deadline))

def assign_priorities(tasks: List[Task], order: List[int], field: str):
    """
    Assign 1..N priorities according to 'order' into either OrigPriority or RescuePriority.
    field ∈ {"OrigPriority","RescuePriority"}
    """
    for rank, idx in enumerate(order, start=1):
        if field == "OrigPriority":
            tasks[idx].OrigPriority = rank
        else:
            tasks[idx].RescuePriority = rank

def compute_response_times(tasks: List[Task], use_rescue_priorities: bool):
    """
    Fixed-priority Response-Time Analysis (no blocking). Uses either OrigPriority or RescuePriority.
    Skips tasks with Dropped=1 in rescue mode.
    Writes ResponseBefore/MissBefore or ResponseAfter/MissAfter accordingly.
    """
    n = len(tasks)
    # build priority map
    prio = [t.RescuePriority if use_rescue_priorities else t.OrigPriority for t in tasks]
    dropped = [t.Dropped for t in tasks] if use_rescue_priorities else [0]*n

    responses = [0]*n
    for i in range(n):
        if use_rescue_priorities and dropped[i]:
            responses[i] = 0
            continue

        Ci = tasks[i].ExecTime
        Ri = Ci
        # Iterate until convergence
        for _ in range(50):
            interference = 0
            for j in range(n):
                if j == i: 
                    continue
                if use_rescue_priorities and dropped[j]:
                    continue
                # strictly higher priority means smaller number
                if prio[j] > 0 and prio[i] > 0 and prio[j] < prio[i]:
                    interference += ceil_div(Ri, tasks[j].Period) * tasks[j].ExecTime
            Rnext = Ci + interference
            if Rnext == Ri:
                break
            if Rnext > 10**6:  # runaway guard
                Ri = Rnext
                break
            Ri = Rnext
        responses[i] = int(Ri)

    # write back
    for i in range(n):
        if use_rescue_priorities:
            if tasks[i].Dropped:
                tasks[i].ResponseAfter = 0
                tasks[i].MissAfter = 0
            else:
                tasks[i].ResponseAfter = responses[i]
                tasks[i].MissAfter = 1 if responses[i] > tasks[i].Deadline else 0
        else:
            tasks[i].ResponseBefore = responses[i]
            tasks[i].MissBefore = 1 if responses[i] > tasks[i].Deadline else 0

def utilization_scaled(tasks: List[Task], only_hi: bool=False) -> int:
    """
    Return sum(C/T) scaled by 1e6 to avoid floating error.
    """
    total = 0
    for t in tasks:
        if only_hi and t.Criticality == 0:
            continue
        total += (t.ExecTime * 1_000_000) // t.Period
    return total

def ensure_at_least_one_hi(tasks: List[Task]):
    if not any(t.Criticality == 1 for t in tasks):
        random.choice(tasks).Criticality = 1

def generate_candidate_set(set_id: int) -> List[Task]:
    tasks = []
    for i in range(NUM_TASKS):
        T = random.randint(PERIOD_MIN, PERIOD_MAX)
        C = random.randint(C_MIN, C_MAX)
        # realism clamp
        C_cap = max(1, int(CAP_EXEC_FRACTION_OF_T * T))
        if C > C_cap:
            C = C_cap
        D = T + random.randint(0, D_SLACK_MAX)
        crit = 1 if random.randint(0, 99) < HI_RATIO_PCT else 0
        t = Task(
            TaskSet=set_id, TaskID=i, Criticality=crit,
            ExecTime=C, Period=T, Deadline=D
        )
        t.TaskUtilPct = (100 * C) // T
        tasks.append(t)
    ensure_at_least_one_hi(tasks)
    return tasks

def rescue_A(tasks: List[Task]):
    """HI-first (DM inside each group). Sets RescuePriority for all, Dropped=0."""
    for t in tasks:
        t.Dropped = 0
    order = by_crit_then_deadline(tasks)
    assign_priorities(tasks, order, "RescuePriority")

def rescue_B_hi_only(tasks: List[Task]):
    """Drop LO tasks; DM among HI only. LO get RescuePriority=-1, Dropped=1."""
    # drop LO
    for t in tasks:
        if t.Criticality == 0:
            t.Dropped = 1
            t.RescuePriority = -1
        else:
            t.Dropped = 0
    # DM among HI
    hi_indices = [i for i,t in enumerate(tasks) if t.Criticality == 1]
    hi_order = sorted(hi_indices, key=lambda i: tasks[i].Deadline)
    # assign compact priorities 1..H
    for rank, idx in enumerate(hi_order, start=1):
        tasks[idx].RescuePriority = rank

def finalize_set_meta(tasks: List[Task], mode: int):
    U_all = utilization_scaled(tasks, only_hi=False)
    U_hi = utilization_scaled(tasks, only_hi=True)
    set_util_pct = U_all // 10_000    # => percent
    set_util_pct_hi = U_hi // 10_000

    for t in tasks:
        t.SetUtilPct = int(set_util_pct)
        t.SetUtilPctHI = int(set_util_pct_hi)
        t.Mode = mode

def generate_one_valid_taskset(set_id: int) -> Tuple[bool, List[Task]]:
    """
    Returns (ok, tasks). 'ok' is True if generated and passed necessary condition.
    """
    tasks = generate_candidate_set(set_id)

    # Necessary condition: sum(C/T) <= 1
    if utilization_scaled(tasks) > 1_000_000:
        return False, []

    # Original priorities: DM
    order_dm = dm_order(tasks)
    assign_priorities(tasks, order_dm, "OrigPriority")
    # Compute RTA before rescue
    compute_response_times(tasks, use_rescue_priorities=False)

    any_miss = any(t.MissBefore == 1 for t in tasks)
    if not any_miss:
        # No rescue needed
        # Mirror OrigPriority to RescuePriority and R0->R1
        for t in tasks:
            t.RescuePriority = t.OrigPriority
            t.ResponseAfter = t.ResponseBefore
            t.MissAfter = t.MissBefore
            t.Dropped = 0
        finalize_set_meta(tasks, mode=0)
        return True, tasks

    # Rescue A: HI-first
    rescue_A(tasks)
    compute_response_times(tasks, use_rescue_priorities=True)
    hi_ok = all((t.MissAfter == 0) for t in tasks if t.Criticality == 1 and t.Dropped == 0)
    if hi_ok:
        finalize_set_meta(tasks, mode=1)
        return True, tasks

    # Rescue B: HI-only
    rescue_B_hi_only(tasks)
    compute_response_times(tasks, use_rescue_priorities=True)
    hi_ok_b = all((t.MissAfter == 0) for t in tasks if t.Criticality == 1 and t.Dropped == 0)
    # We keep the set regardless (mode=2 shows HI-only attempted)
    finalize_set_meta(tasks, mode=2)
    return True, tasks


# -----------------------------
# Main
# -----------------------------
def main():
    random.seed(RANDOM_SEED)

    header = [
        "TaskSet","TaskID","Criticality","ExecTime","Period","Deadline",
        "OrigPriority","RescuePriority","ResponseBefore","MissBefore",
        "ResponseAfter","MissAfter","Dropped","TaskUtilPct","SetUtilPct","SetUtilPctHI","Mode"
    ]

    rows_written = 0
    set_id = 0

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        while set_id < NUM_TASKSETS:
            ok, tasks = generate_one_valid_taskset(set_id)
            if not ok:
                # discard; regenerate same set_id
                continue
            # write one row per task
            for t in tasks:
                writer.writerow([
                    t.TaskSet, t.TaskID, t.Criticality, t.ExecTime, t.Period, t.Deadline,
                    t.OrigPriority, t.RescuePriority, t.ResponseBefore, t.MissBefore,
                    t.ResponseAfter, t.MissAfter, t.Dropped, t.TaskUtilPct,
                    t.SetUtilPct, t.SetUtilPctHI, t.Mode
                ])
                rows_written += 1
            set_id += 1

    print(f"Wrote {rows_written} rows to {OUTPUT_CSV} "
          f"({NUM_TASKSETS} tasksets × {NUM_TASKS} tasks).")

if __name__ == "__main__":
    main()
