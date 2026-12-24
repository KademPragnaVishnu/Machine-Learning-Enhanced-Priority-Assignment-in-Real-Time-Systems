import joblib
import pandas as pd

bundle = joblib.load("mode_classifier_random_forest.pkl")
rf = bundle["model"]
feature_cols = bundle["feature_cols"]

# set_df should contain one row per TaskSet with the same engineered columns used for training
# (Tasks, HI_Count, LO_Count, HI_Ratio, SetUtil, SetUtilHI, SetUtilLO, C_mean, ... Slack_max)
# Example:
X_new = set_df[feature_cols].values
pred_mode = rf.predict(X_new)
9