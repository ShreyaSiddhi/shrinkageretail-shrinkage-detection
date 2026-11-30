"""One command: generate data -> detect -> attribute -> save to SQLite -> print report."""
import os, pandas as pd, db, generate_data
from engine import CAUSES, LABELS, run, build_alerts, evaluate

if not os.path.exists("retail_data.csv"):
    generate_data.simulate().to_csv("retail_data.csv", index=False)
df = run(pd.read_csv("retail_data.csv", parse_dates=["date"]))
db.save(df)

sales, loss = (df.pos_sold * df.price).sum(), df.shrink_value.sum()
acc, n = evaluate(df)
print(f"Records: {len(df):,} | Sales: Rs {sales:,.0f} | Shrinkage: Rs {loss:,.0f} ({loss / sales * 100:.2f}% of sales)")
print(f"Anomalies flagged: {int(df.anomaly.sum())} | Attribution accuracy (synthetic truth): {acc * 100:.1f}% on {n} events\n")
print("Loss by cause (Rs):")
for c in CAUSES:
    print(f"  {LABELS[c]:<26}{df[f'inr_{c}'].sum():>12,.0f}")
print("\nTop alerts:")
for _, r in build_alerts(df, 10).iterrows():
    print(f"  {r.alert}\n     -> {r.action}")
print("\nSaved to shrinkage.db. Launch dashboard: streamlit run app.py")
