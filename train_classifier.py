"""Optional ML attribution: Random Forest vs the rule engine (trained on synthetic labelled data)."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import db
from engine import run

df = db.load() if db.exists() else run(pd.read_csv("retail_data.csv", parse_dates=["date"]))
d = df[(df.shrink_qty > 0) & (df.true_cause != "none")].copy()
d["cat_code"] = d.category.astype("category").cat.codes
d["perishable"] = d.perishable.astype(int)
F = ["shrink_qty", "supplier_gap", "void_count", "near_expiry_qty", "night_flag", "perishable", "price", "cat_code"]
cut = d.date.quantile(0.75)                        # time-based split: train on past, test on future
tr, te = d[d.date <= cut], d[d.date > cut]
rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0).fit(tr[F], tr.true_cause)
pred = rf.predict(te[F])
print(f"Random Forest accuracy: {(pred == te.true_cause).mean() * 100:.1f}%  |  Rule engine: {(te.pred_cause == te.true_cause).mean() * 100:.1f}%\n")
print(classification_report(te.true_cause, pred, zero_division=0))
print("Feature importance:", dict(sorted(zip(F, rf.feature_importances_.round(3)), key=lambda x: -x[1])))
