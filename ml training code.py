# train_rtes.py
# 1) Load your dataset
# 2) Engineer RT features (utilization, slack, density, system_load_level)
# 3) Train Decision Tree on chosen target (priority or missed deadline)
# 4) Evaluate and export to C for ARIES

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Optional: export to C (install if missing: pip install m2cgen)
M2C = True
try:
    import m2cgen as m2c
except Exception as e:
    M2C = False
    print("Note: m2cgen not available; C export will be skipped. Install with: pip install m2cgen")

# ---------------- USER SETTINGS ----------------
file_path = "rtes_task_dataset.csv"    # change to full path if needed
POSSIBLE_PRIORITY = ["Job_Priority", "priority", "Priority", "prio"]
POSSIBLE_MISS = ["Missed_Deadline", "missed_deadline", "deadline_miss", "Miss"]
# ------------------------------------------------

assert os.path.exists(file_path), f"File not found: {file_path}. Fix file_path or place the CSV here."

df = pd.read_csv(file_path)
print("Loaded dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
orig_cols = df.columns.tolist()

# ---- Normalize names and detect typical columns ----
def find_col(cands):
    for c in cands:
        if c in df.columns:
            return c
    # try case-insensitive fallback
    lower_map = {c.lower(): c for c in df.columns}
    for c in cands:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None

# Try to detect likely time columns (adapt if different in your CSV)
period_col   = find_col(["Period_ms","Period","period_ms","period"])
deadline_col = find_col(["Deadline_ms","Deadline","deadline_ms","deadline"])
exec_col     = find_col(["Exec_us","Exec_Time_us","ExecTime_us","Exec_ms","Exec_Time","execution_time","burst_time","ExecTime"])
resp_col     = find_col(["Response_ms","Response_Time","Finish_ms","Completion_ms","response"])

priority_col = find_col(POSSIBLE_PRIORITY)
miss_col     = find_col(POSSIBLE_MISS)

print("\nDetected columns:")
print("period_col  :", period_col)
print("deadline_col:", deadline_col)
print("exec_col    :", exec_col)
print("resp_col    :", resp_col)
print("priority_col:", priority_col)
print("miss_col    :", miss_col)

# ---- Build standard numeric columns (ms) ----
# Period
if period_col is not None:
    df["period_ms"] = pd.to_numeric(df[period_col], errors="coerce")
else:
    raise ValueError("No 'Period' column found. Add/rename a period column (e.g., Period or Period_ms).")

# Deadline
if deadline_col is not None:
    df["deadline_ms"] = pd.to_numeric(df[deadline_col], errors="coerce")
else:
    # If no explicit deadline, use D=T as a fallback (not ideal but workable)
    print("No 'Deadline' column found; using deadline_ms = period_ms as fallback.")
    df["deadline_ms"] = df["period_ms"]

# Exec time (normalize to ms)
if exec_col is not None:
    exec_vals = pd.to_numeric(df[exec_col], errors="coerce")
    # Heuristic: treat values > 10000 as microseconds → convert to ms
    if exec_vals.median(skipna=True) is not None and exec_vals.median() > 10000:
        df["exec_ms"] = exec_vals / 1000.0
    else:
        df["exec_ms"] = exec_vals * 1.0
else:
    raise ValueError("No execution time column found. Add/rename (e.g., Exec_Time, Exec_ms, Exec_us).")

# Response time (ms). If missing, approximate with exec_ms (weak, but lets you proceed)
if resp_col is not None:
    resp_vals = pd.to_numeric(df[resp_col], errors="coerce")
    if resp_vals.median(skipna=True) is not None and resp_vals.median() > 10000:
        df["response_ms"] = resp_vals / 1000.0
    else:
        df["response_ms"] = resp_vals * 1.0
else:
    print("No Response_Time column found; approximating response_ms ≈ exec_ms (adjust later).")
    df["response_ms"] = df["exec_ms"]

# ---- Derived real-time features ----
df["utilization"] = (df["exec_ms"] / df["period_ms"]).replace([np.inf, -np.inf], np.nan)
df["density"] = (df["exec_ms"] / np.minimum(df["deadline_ms"], df["period_ms"])).replace([np.inf, -np.inf], np.nan)
df["slack_ms"] = (df["deadline_ms"] - df["response_ms"])

# Discretized system load level (for explainability or RL-style features)
def load_level(u):
    if pd.isna(u): return "Unknown"
    if u < 0.4: return "Low"
    if u < 0.8: return "Medium"
    return "High"
df["system_load_level"] = df["utilization"].apply(load_level)

# If missed_deadline not provided, compute it
if miss_col is None:
    df["Missed_Deadline"] = (df["response_ms"] > df["deadline_ms"]).astype(int)
    miss_col = "Missed_Deadline"

# ---- Choose target (manually override) ----
# Force target to MissedDeadline instead of Priority
target_col = "MissedDeadline"
print("\nTarget set manually to:", target_col)

# ---- Prepare feature set ----
numeric_features = ["period_ms","deadline_ms","exec_ms","response_ms","utilization","slack_ms","density"]
# Optional categorical: system_load_level
use_categorical = True

X = df[numeric_features].copy()
if use_categorical and "system_load_level" in df.columns:
    # Encode categorical to integers
    X["system_load_level"] = df["system_load_level"].astype("category").cat.codes

# Target (encode if non-numeric)
y_raw = df[target_col]
if y_raw.dtype == object or str(y_raw.dtype).startswith("category"):
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_map = dict(enumerate(le.classes_))
    print("Encoded target classes:", class_map)
else:
    y = y_raw.values
    class_map = None

# Drop NaNs
data = X.join(pd.Series(y, name="target")).dropna()
X = data.drop(columns=["target"]).astype(float)
y = data["target"].astype(int).values

print("\nFeature columns used:", X.columns.tolist())
print("Training rows:", len(X))

# ---- Train/test split & model ----
from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None)

clf = DecisionTreeClassifier(max_depth=6, random_state=42)
clf.fit(Xtr, ytr)

yp = clf.predict(Xte)
print("\nAccuracy:", accuracy_score(yte, yp))
print("\nClassification report:\n", classification_report(yte, yp))
print("\nConfusion matrix:\n", confusion_matrix(yte, yp))

print("\nDecision rules (text view):\n")
print(export_text(clf, feature_names=list(X.columns)))

# ---- Save processed dataset & feature order note ----
out_csv = "rtes_processed_for_training.csv"
data_out = data.copy()
data_out.to_csv(out_csv, index=False)
print("\nSaved processed training data to:", out_csv)

feat_note = "rtes_feature_order.txt"
with open(feat_note, "w") as f:
    f.write("Feature order used for training/inference:\n")
    for i, c in enumerate(X.columns.tolist()):
        f.write(f"{i}: {c}\n")
    if class_map:
        f.write("\nTarget class mapping:\n")
        for k,v in class_map.items():
            f.write(f"{k} -> {v}\n")
print("Saved feature order note to:", feat_note)

# ---- Export to C (optional) ----
if M2C:
    try:
        c_code = m2c.export_to_c(clf)
        with open("rtes_priority_model.c", "w") as f:
            f.write(c_code)
        print("Exported C model to: rtes_priority_model.c")
    except Exception as e:
        print("C export failed:", e)
        print("If needed: pip install m2cgen")
else:
    print("Skipping C export (m2cgen not installed).")

