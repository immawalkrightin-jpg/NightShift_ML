"""Gate 0: does this dataset contain learnable signal? Uses training machines only."""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

PATH = sys.argv[1] if len(sys.argv) > 1 else r"D:\Academic_projects\Machine Learning\Datasets\mf&p\Industrial_IoT_Predictive_Maintenance_250k.csv"
# "None" is a real Failure_Type label; pandas would otherwise read it as missing
df = pd.read_csv(PATH, keep_default_na=False, na_values=[""])
y = df["Failure_Flag"]
print("shape", df.shape, "| failure rate", round(y.mean(), 4))
print("missing cells", int(df.isna().sum().sum()), "| exact duplicates", int(df.duplicated().sum()))
print("duplicate Machine_ID+Timestamp", int(df.duplicated(["Machine_ID", "Timestamp"]).sum()))

# Same split as the project: folds 0-1 test, 2 validation, 3 calibration, 4-9 train
folds = list(StratifiedGroupKFold(10, shuffle=True, random_state=42).split(df, y, df["Machine_ID"]))
train = df.iloc[np.concatenate([folds[i][1] for i in range(4, 10)])].copy()
yt = train["Failure_Flag"]

print("\nFailure_Type share within each Failure_Flag value")
print(pd.crosstab(train["Failure_Flag"], train["Failure_Type"], normalize="index").round(3).T)
static = train.groupby("Machine_ID")[["Factory_ID", "Machine_Type", "Installation_Year"]].nunique()
print("\nshare of machines whose 'fixed' attribute changes\n", (static > 1).mean().round(3))
mech = train["Torque_Nm"] * train["RPM"] * 2 * np.pi / 60000
print("\ncorr(Power_kW, torque x speed)", round(train["Power_kW"].corr(mech), 3))
print("corr(Power_kW, V x I)", round(train["Power_kW"].corr(train["Voltage_V"] * train["Current_A"]), 3))

ts = pd.to_datetime(train["Timestamp"])
train["Days_Since_Maintenance"] = (ts - pd.to_datetime(train["Last_Maintenance_Date"])).dt.total_seconds() / 86400
train["Machine_Age"] = ts.dt.year - train["Installation_Year"]

safe = ["Temperature_C", "Vibration_mm_s", "Pressure_bar", "Voltage_V", "Current_A", "Humidity_Percent",
        "Noise_dB", "RPM", "Torque_Nm", "Power_kW", "Runtime_Hours", "Utilization_Percent",
        "Ambient_Temperature", "Air_Quality_Index", "Dust_Level", "Days_Since_Maintenance",
        "Machine_Age", "Machine_Type"]
suspect = ["Days_To_Failure", "Remaining_Useful_Life", "Predictive_Risk_Score", "Sensor_Health_Score",
           "Downtime_Hours", "Maintenance_Cost_USD", "Spare_Parts_Replaced", "Efficiency_Score",
           "Failure_Type", "Criticality_Level"]

def encode(cols):
    X = train[cols].copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes
    return X.astype("float32")

def cv(X, target):
    pr, roc = [], []
    for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X, target, train["Machine_ID"]):
        m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
                                           early_stopping=False, random_state=0)
        p = m.fit(X.iloc[a], target.iloc[a]).predict_proba(X.iloc[b])[:, 1]
        pr.append(average_precision_score(target.iloc[b], p))
        roc.append(roc_auc_score(target.iloc[b], p))
    return np.mean(pr), np.mean(roc)

print("\nbaseline PR-AUC (failure rate)", round(yt.mean(), 4))
shuffled = pd.Series(np.random.default_rng(0).permutation(yt.values), index=yt.index)
results = {"safe features": cv(encode(safe), yt),
           "safe, shuffled labels": cv(encode(safe), shuffled),
           "safe + suspect columns": cv(encode(safe + suspect), yt)}
for name, (pr, roc) in results.items():
    print(f"{name:25s} PR-AUC {pr:.4f}  ROC-AUC {roc:.4f}")

pr, roc = results["safe features"]
lift = pr / yt.mean()
if roc < 0.55 and lift < 1.2:
    verdict = "NO USABLE SIGNAL: do not claim early-warning ability"
elif roc < 0.70:
    verdict = "WEAK SIGNAL: treat as a demonstration, review targets before tuning"
else:
    verdict = "SIGNAL PRESENT: continue the plan (check for leakage if near 1.0)"
print(f"\nPR lift {lift:.2f}x -> {verdict}")
