"""
train.py - run this ONCE:  python train.py
It prepares the data, trains three models, compares them, runs the
"network vs sensor vs production" fairness test, and saves everything the
dashboard needs into the models/ folder.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from features import FEATURES, GROUPS, LABELS, build

ROOT = Path(__file__).parent
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)
SEED = 42

# ---------------------------------------------------------------- 1. data
df = build(ROOT / "data" / "Thales_Group_Manufacturing.csv")
print(f"Rows: {len(df):,}   from {df.Datetime.min()}  to  {df.Datetime.max()}")

# Time-based split: train on the past (first 80%), test on the future (last 20%)
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()
df["Split"] = np.where(np.arange(len(df)) < cut, "train", "test")
print("Train until:", train.Datetime.max(), "| Test from:", test.Datetime.min())
print("Test label mix:", test.Efficiency_Status.value_counts(normalize=True).round(3).to_dict())

Xtr, ytr, Xte, yte = train[FEATURES], train.y, test[FEATURES], test.y
w_tr = compute_sample_weight("balanced", ytr)   # fixes class imbalance


def xgb():
    return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1,
                         subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                         eval_metric="mlogloss", random_state=SEED, n_jobs=-1)


# ---------------------------------------------------------------- 2. models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED),
    "XGBoost": xgb(),
}
interpretability = {  # simple human rating, explained in the paper
    "Logistic Regression": "High - one weight per feature",
    "Random Forest": "Medium - importance + SHAP",
    "XGBoost": "Medium - importance + exact SHAP",
}

results, fitted = {}, {}
for name, m in models.items():
    t0 = time.time()
    if name == "Logistic Regression":
        m.fit(Xtr, ytr, logisticregression__sample_weight=w_tr)
    else:
        m.fit(Xtr, ytr, sample_weight=w_tr)
    secs = time.time() - t0
    pred = m.predict(Xte)
    # stability = how much macro-F1 wobbles between 4 consecutive slices of the test period
    chunks = np.array_split(np.arange(len(test)), 4)
    f1s = [f1_score(yte.iloc[c], pred[c], average="macro") for c in chunks]
    results[name] = dict(
        accuracy=float(accuracy_score(yte, pred)),
        macro_f1=float(f1_score(yte, pred, average="macro")),
        f1_per_class={l: float(v) for l, v in zip(LABELS, f1_score(yte, pred, average=None, labels=[0, 1, 2]))},
        stability_std=float(np.std(f1s)),
        train_seconds=round(secs, 1),
        interpretability=interpretability[name],
        confusion=confusion_matrix(yte, pred, labels=[0, 1, 2]).tolist(),
    )
    fitted[name] = m
    print(f"{name:20s} acc={results[name]['accuracy']:.4f}  macroF1={results[name]['macro_f1']:.4f}  ({secs:.1f}s)")

# Production model: best macro-F1; XGBoost wins ties (fast + exact SHAP explanations)
best = max(results, key=lambda k: results[k]["macro_f1"])
prod_name = "XGBoost" if results["XGBoost"]["macro_f1"] >= results[best]["macro_f1"] - 0.002 else best
print("Production model:", prod_name)
prod = fitted[prod_name]

# ---------------------------------------------------------------- 3. fairness test
ablation = {}
for gname, cols in {**GROUPS, "Everything": FEATURES}.items():
    if gname == "Everything":
        cols = FEATURES
    mdl = xgb().fit(train[cols], ytr, sample_weight=w_tr)
    p = mdl.predict(test[cols])
    ablation[gname] = dict(accuracy=float(accuracy_score(yte, p)),
                           macro_f1=float(f1_score(yte, p, average="macro")),
                           n_features=len(cols))
    print(f"  ablation {gname:26s} macroF1={ablation[gname]['macro_f1']:.3f}")
# And: everything EXCEPT network features -> does the network matter at all?
no_net = [c for c in FEATURES if c not in GROUPS["Network only"]]
p = xgb().fit(train[no_net], ytr, sample_weight=w_tr).predict(test[no_net])
ablation["Everything except network"] = dict(
    accuracy=float(accuracy_score(yte, p)), macro_f1=float(f1_score(yte, p, average="macro")),
    n_features=len(no_net))

# ---------------------------------------------------------------- 4. simple rule vs AI
E, S = "Error_Rate_%", "Production_Speed_units_per_hr"


def simple_rule(d):
    high = (d[E] <= 2) & (d[S] > 400)
    low = (d[E] > 5) | (d[S] <= 200)
    return np.where(low, 0, np.where(high, 2, 1))


rp = simple_rule(test)
rule = dict(accuracy=float(accuracy_score(yte, rp)),
            macro_f1=float(f1_score(yte, rp, average="macro")),
            text=["LOW    if Error_Rate > 5%  OR  Production_Speed <= 200 units/hr",
                  "HIGH   if Error_Rate <= 2%  AND Production_Speed > 400 units/hr",
                  "MEDIUM otherwise"])
print("Simple 3-line rule macroF1:", round(rule["macro_f1"], 4))

# ---------------------------------------------------------------- 5. score every row
proba = prod.predict_proba(df[FEATURES])
df["Pred"] = proba.argmax(1)
df["Pred_Label"] = [LABELS[i] for i in df.Pred]
df["Confidence"] = proba.max(1)
for i, l in enumerate(LABELS):
    df[f"P_{l}"] = proba[:, i]
conf_test = df.loc[df.Split == "test", "Confidence"]

imp = pd.Series(prod.feature_importances_ if hasattr(prod, "feature_importances_") else 0,
                index=FEATURES).sort_values(ascending=False)

keep = ["Datetime", "Date", "Machine_ID", "Operation_Mode", *FEATURES[:9],
        *FEATURES[9 + 3:], "Efficiency_Status", "Split", "Pred_Label", "Confidence",
        "P_Low", "P_Medium", "P_High"]
keep = list(dict.fromkeys(keep))
df[keep].to_parquet(OUT / "scored.parquet", index=False)
joblib.dump(prod, OUT / "model.joblib")

ranges = {c: dict(min=float(df[c].min()), max=float(df[c].max()),
                  median=float(df[c].median())) for c in FEATURES if not c.startswith("Mode_")}
meta = dict(
    rows=int(len(df)), machines=int(df.Machine_ID.nunique()),
    start=str(df.Datetime.min()), end=str(df.Datetime.max()),
    train_end=str(train.Datetime.max()), test_start=str(test.Datetime.min()),
    label_share=df.Efficiency_Status.value_counts(normalize=True).round(4).to_dict(),
    production_model=prod_name, models=results, ablation=ablation, simple_rule=rule,
    importance=imp.round(5).to_dict(), ranges=ranges,
    confidence=dict(mean=float(conf_test.mean()),
                    share_below_90=float((conf_test < 0.90).mean()),
                    share_below_70=float((conf_test < 0.70).mean())),
)
(OUT / "metrics.json").write_text(json.dumps(meta, indent=2))
print("Saved to", OUT)
print("Test confidence: mean %.3f | below 90%%: %.2f%%" %
      (meta["confidence"]["mean"], 100 * meta["confidence"]["share_below_90"]))
