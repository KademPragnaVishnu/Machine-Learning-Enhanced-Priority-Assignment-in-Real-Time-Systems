"""
qlearning_scheduler.py

Q-Learning environment + trainer for adaptive priority assignment in RT systems.

Usage: run in Spyder / terminal. It will:
 - load no external CSV (it can generate synthetic sets if desired),
 - or you can point it to your generated CSV (rtes_qlearning_dataset.csv)
 - train a tabular Q-learner that maps discretized states -> action (0,1,2)
 - save Q-table to qtable.npy and metadata to qmeta.json
"""

import numpy as np
import pandas as pd
import json
import os
from collections import defaultdict
from math import ceil
import matplotlib.pyplot as plt

# ---------------------- hyperparameters ----------------------
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# dataset options: either set CSV_PATH to your generated csv or None to generate on the fly
CSV_PATH = "rtes_qlearning_dataset.csv"   # set to your CSV or None
# if CSV_PATH is None, we'll generate random sets on the fly (simple generator)
NUM_TASKS = 10

# Q-learning hyperparams
EPISODES = 12000
MAX_STEPS_PER_EPISODE = 5   # each episode simulates a few scheduling intervals
ALPHA = 0.2                 # learning rate
GAMMA = 0.95                # discount factor
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_EPISODES = int(EPISODES * 0.7)

# State discretization bins (coarse — tune to your workload)
UTOTAL_BINS = [0.6, 0.8, 1.0, 1.2]   # boundaries for total utilization
UHI_FRAC_BINS = [0.2, 0.4, 0.6, 0.8] # fraction HI util / total util
SLACK_MIN_BINS = [-1000, 0, 10, 30, 1000]  # min slack (deadline - response) categories

ACTIONS = [0, 1, 2]  # 0:DM, 1:HI-first, 2:HI-only

# Reward weights (tune these to emphasize HI preservation)
REW_HI_SAFE = 10.0
REW_HI_MISS_PENALTY = -12.0
REW_LO_MISS_PENALTY = -2.0
REW_UTIL_BALANCE = 1.0   # small bonus for utilization near 0.9
REW_ACTION_SWITCH_PENALTY = -0.5  # penalize frequent switching

SAVE_QFILE = "qtable.npy"
SAVE_META = "qmeta.json"

# ---------------------- utility functions ----------------------
def ceil_div(a, b):
    return (a + b - 1) // b

def compute_response_times(C, T, priorities, dropped_mask=None, max_iters=100):
    """
    Fixed-priority Response Time Analysis (RTA).
    - C, T: arrays of ints (len n)
    - priorities: array of ints (1..n) lower number => higher priority
    - dropped_mask: boolean array, if True -> task is dropped (response=0)
    Returns R array (ints)
    """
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
            interference = 0
            for j in range(n):
                if j == i or dropped_mask[j]:
                    continue
                if priorities[j] < priorities[i]:  # j has higher priority
                    interference += ceil_div(Ri, T[j]) * int(C[j])
            Rnext = int(C[i] + interference)
            if Rnext == Ri:
                break
            if Rnext > 10**8:
                Ri = Rnext
                break
            Ri = Rnext
        R[i] = Ri
    return R

def apply_action_get_priorities(action, deadlines, criticalities):
    """
    Given action (0,1,2) and arrays deadlines, criticalities, produce:
    - priorities array (1..n) or -1 for dropped tasks (in HI-only)
    - dropped_mask boolean array
    """
    n = len(deadlines)
    idx = np.arange(n)
    if action == 0:
        # DM: sort by deadline ascending
        order = np.argsort(deadlines)
        prio = np.empty(n, dtype=int)
        for rank, k in enumerate(order):
            prio[k] = rank + 1
        dropped = np.zeros(n, dtype=bool)
    elif action == 1:
        # HI-first: HI group then LO group; within each DM
        hi_idx = idx[criticalities == 1]
        lo_idx = idx[criticalities == 0]
        # sort each group by deadline
        hi_sorted = hi_idx[np.argsort(deadlines[hi_idx])] if len(hi_idx) else np.array([], dtype=int)
        lo_sorted = lo_idx[np.argsort(deadlines[lo_idx])] if len(lo_idx) else np.array([], dtype=int)
        order = np.concatenate([hi_sorted, lo_sorted])
        prio = np.empty(n, dtype=int)
        for rank, k in enumerate(order):
            prio[k] = rank + 1
        dropped = np.zeros(n, dtype=bool)
    else:
        # HI-only: drop LO tasks (mark dropped), DM among HI
        hi_idx = idx[criticalities == 1]
        hi_sorted = hi_idx[np.argsort(deadlines[hi_idx])] if len(hi_idx) else np.array([], dtype=int)
        prio = np.full(n, -1, dtype=int)
        dropped = criticalities == 0
        for rank, k in enumerate(hi_sorted):
            prio[k] = rank + 1
    return prio, dropped

def discretize_state(set_util, set_util_hi, slack_min):
    """
    Map continuous values to discrete bins (tuple indices).
    """
    # total util bin
    ut = set_util
    ut_bin = 0
    for b in UTOTAL_BINS:
        if ut > b:
            ut_bin += 1
        else:
            break
    # hi fraction: use set_util_hi / (set_util + eps)
    frac = set_util_hi / (set_util + 1e-9)
    hi_bin = 0
    for b in UHI_FRAC_BINS:
        if frac > b:
            hi_bin += 1
        else:
            break
    # slack min bins
    s = slack_min
    slack_bin = 0
    for b in SLACK_MIN_BINS[1:]:
        if s > b:
            slack_bin += 1
        else:
            break
    return (ut_bin, hi_bin, slack_bin)

def state_to_index(state, shape):
    """Map tuple state -> flat index for Q-table"""
    # shape is (len(UTOTAL_BINS)+1, len(UHI_FRAC_BINS)+1, len(SLACK_MIN_BINS))
    i = state[0]
    j = state[1]
    k = state[2]
    return i * (shape[1]*shape[2]) + j * shape[2] + k

# ---------------------- environment and reward ----------------------
def compute_reward(n_hi_missed, n_lo_missed, set_util, prev_action, action):
    """
    Reward function that prioritizes HI tasks.
    """
    r = 0.0
    if n_hi_missed == 0:
        r += REW_HI_SAFE
    else:
        r += REW_HI_MISS_PENALTY * n_hi_missed
    # penalize lo misses lightly
    if n_lo_missed:
        r += REW_LO_MISS_PENALTY * n_lo_missed
    # small bonus for util close to 0.9 (not too low, not over)
    r += -abs(set_util - 0.9) * REW_UTIL_BALANCE
    # penalize action switching
    if prev_action is not None and action != prev_action:
        r += REW_ACTION_SWITCH_PENALTY
    return r

# ---------------------- data loader / generator ----------------------
def load_dataset(csv_path):
    """
    Load pre-generated CSV into grouped tasksets.
    Assumes columns: TaskSet, TaskID, Criticality, ExecTime, Period, Deadline, ...
    """
    df = pd.read_csv(csv_path)
    groups = []
    for set_id, g in df.groupby("TaskSet"):
        # ensure sorted by TaskID
        g = g.sort_values("TaskID")
        C = g["ExecTime"].to_numpy(dtype=int)
        T = g["Period"].to_numpy(dtype=int)
        D = g["Deadline"].to_numpy(dtype=int)
        crit = g["Criticality"].to_numpy(dtype=int)
        groups.append((C, T, D, crit))
    return groups

def random_generate_taskset(num_tasks=NUM_TASKS):
    """
    Simple random generator similar to earlier script; returns (C,T,D,crit)
    """
    T = np.random.randint(20, 501, size=num_tasks)
    U_target = np.random.uniform(0.2, 1.5)
    parts = np.random.dirichlet(np.ones(num_tasks))
    U_per = parts * U_target
    C = np.maximum(1, np.round(U_per * T).astype(int))
    maxC = np.maximum(1, (0.95 * T).astype(int))
    C = np.minimum(C, maxC)
    D = T + np.random.randint(0, 301, size=num_tasks)
    crit = (np.random.rand(num_tasks) < 0.4).astype(int)
    if crit.sum() == 0:
        crit[np.random.randint(0, num_tasks)] = 1
    return C, T, D, crit

# ---------------------- Q-learning trainer ----------------------
def train_qlearning():
    # prepare tasksets
    if CSV_PATH is not None and os.path.exists(CSV_PATH):
        print("Loading dataset from", CSV_PATH)
        tasksets = load_dataset(CSV_PATH)
    else:
        print("No CSV found; using on-the-fly generator.")
        tasksets = None

    # Q-table sizing
    shape = (len(UTOTAL_BINS)+1, len(UHI_FRAC_BINS)+1, len(SLACK_MIN_BINS))
    n_states = shape[0] * shape[1] * shape[2]
    n_actions = len(ACTIONS)
    Q = np.zeros((n_states, n_actions), dtype=float)

    epsilon = EPS_START
    eps_decay = (EPS_START - EPS_END) / (EPS_DECAY_EPISODES if EPS_DECAY_EPISODES>0 else 1)

    ep_rewards = []
    for ep in range(EPISODES):
        # choose a random taskset for this episode (or generate)
        if tasksets is not None:
            idx = np.random.randint(0, len(tasksets))
            C_init, T_init, D_init, crit_init = tasksets[idx]
            # copy so we can modify between steps
            C = C_init.copy()
            T = T_init.copy()
            D = D_init.copy()
            crit = crit_init.copy()
        else:
            C, T, D, crit = random_generate_taskset()

        prev_action = None
        total_episode_reward = 0.0

        for step in range(MAX_STEPS_PER_EPISODE):
            # compute pre-action RTA under current DM baseline to get slack estimate
            # baseline priorities DM:
            prio_dm = np.empty(len(D), dtype=int)
            order_dm = np.argsort(D)
            for rank, k in enumerate(order_dm):
                prio_dm[k] = rank + 1
            R_baseline = compute_response_times(C, T, prio_dm)
            slack_min = int((D - R_baseline).min())

            set_util = float((C / T).sum())
            set_util_hi = float(((C / T) * (crit==1)).sum())

            state = discretize_state(set_util, set_util_hi, slack_min)
            s_idx = state_to_index(state, shape)

            # choose action (epsilon-greedy)
            if np.random.rand() < epsilon:
                action = np.random.choice(ACTIONS)
            else:
                action = ACTIONS[int(np.argmax(Q[s_idx]))]

            # apply action -> priorities and dropped mask
            prio, dropped = apply_action_get_priorities(action, D, crit)

            # compute response times under this action
            R_after = compute_response_times(C, T, prio, dropped_mask=dropped)
            # misses:
            missed = (R_after > D).astype(int)
            n_hi_missed = int(((missed==1) & (crit==1)).sum())
            n_lo_missed = int(((missed==1) & (crit==0)).sum())

            # reward
            reward = compute_reward(n_hi_missed, n_lo_missed, set_util, prev_action, action)
            total_episode_reward += reward

            # optionally, simulate runtime dynamics: add small jitter to ExecTimes
            # so the agent sees changing conditions across steps
            jitter = np.random.normal(loc=0.0, scale=0.02, size=C.shape)  # +-2% noise
            jitter_c = np.round(jitter * T).astype(int)
            C = np.maximum(1, C + jitter_c)
            # clamp C <= 0.98*T
            C = np.minimum(C, (0.98 * T).astype(int))

            # compute next state
            prio_dm2 = prio_dm  # we can recompute baseline DM each step, but keep simple
            R_baseline2 = compute_response_times(C, T, prio_dm)
            slack_min2 = int((D - R_baseline2).min())
            set_util2 = float((C / T).sum())
            set_util_hi2 = float(((C / T) * (crit==1)).sum())
            next_state = discretize_state(set_util2, set_util_hi2, slack_min2)
            next_idx = state_to_index(next_state, shape)

            # Q update (TD)
            best_next = np.max(Q[next_idx])
            td_target = reward + GAMMA * best_next
            td_error = td_target - Q[s_idx, action]
            Q[s_idx, action] += ALPHA * td_error

            prev_action = action

        # episode end
        ep_rewards.append(total_episode_reward)
        # decay epsilon
        if ep < EPS_DECAY_EPISODES:
            epsilon = max(EPS_END, epsilon - eps_decay)

        if (ep+1) % 500 == 0 or ep==0:
            avg_r = np.mean(ep_rewards[-500:]) if len(ep_rewards) >= 1 else 0
            print(f"Episode {ep+1}/{EPISODES}  eps={epsilon:.3f}  recent_avg_reward={avg_r:.3f}")

    # save Q-table and metadata
    np.save(SAVE_QFILE, Q)
    meta = {
        "shape": shape,
        "actions": ACTIONS,
        "utotal_bins": UTOTAL_BINS,
        "uhi_bins": UHI_FRAC_BINS,
        "slack_bins": SLACK_MIN_BINS,
        "episodes": EPISODES,
        "alpha": ALPHA, "gamma": GAMMA,
        "eps_final": epsilon
    }
    with open(SAVE_META, "w") as f:
        json.dump(meta, f, indent=2)
    print("Training finished. Q-table saved to", SAVE_QFILE, "meta to", SAVE_META)

    # quick evaluation on held-out random tasksets
    eval_rewards = evaluate_policy(Q, shape, num_eval=500, dataset=tasksets)
    print(f"Eval avg reward over 500 runs: {np.mean(eval_rewards):.3f}, std {np.std(eval_rewards):.3f}")

    # plot training reward curve
    plt.figure(figsize=(7,3))
    smoothed = pd.Series(ep_rewards).rolling(200, min_periods=1).mean()
    plt.plot(smoothed)
    plt.title("Training: Smoothed Episode Reward (window=200)")
    plt.xlabel("Episode")
    plt.ylabel("Avg Reward")
    plt.grid(True)
    plt.show()

    return Q, meta

def evaluate_policy(Q, shape, num_eval=200, dataset=None):
    """Run deterministic greedy policy on random sets and return episode rewards list."""
    rewards = []
    for _ in range(num_eval):
        if dataset is not None:
            idx = np.random.randint(0, len(dataset))
            C_init, T_init, D_init, crit_init = dataset[idx]
            C = C_init.copy(); T = T_init.copy(); D = D_init.copy(); crit = crit_init.copy()
        else:
            C, T, D, crit = random_generate_taskset()

        prev_action = None
        total_reward = 0.0
        for step in range(MAX_STEPS_PER_EPISODE):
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
            reward = compute_reward(n_hi_missed, n_lo_missed, set_util, prev_action, action)
            total_reward += reward
            # small jitter
            jitter = np.random.normal(0, 0.02, size=C.shape)
            jitter_c = np.round(jitter * T).astype(int)
            C = np.maximum(1, C + jitter_c)
            C = np.minimum(C, (0.98 * T).astype(int))
            prev_action = action
        rewards.append(total_reward)
    return rewards

if __name__ == "__main__":
    Q, meta = train_qlearning()



