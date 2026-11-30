# TX-MGT-01 Retail Shrinkage Detection & Loss Attribution (100% Python)

    pip install -r requirements.txt
    python generate_data.py       # synthetic data -> retail_data.csv
    python run_pipeline.py        # detect + attribute + save to shrinkage.db + console report
    streamlit run app.py          # dashboard
    python train_classifier.py    # optional: Random Forest vs rule engine

| File | Role |
|---|---|
| generate_data.py | Synthetic 5 stores x 60 SKUs x 120 days, with injected problems |
| engine.py | Shrinkage calc, detection (Isolation Forest + robust z-score), rule-based attribution, alerts |
| db.py | SQLite storage |
| run_pipeline.py | End-to-end CLI run and report |
| app.py | Streamlit dashboard (overview, loss by cause, alerts, drill-down, CSV upload) |
| train_classifier.py | Optional Random Forest attribution (time-based train/test split) |

Injected stories: Patia theft (Personal Care), Cuttack spoilage (Dairy/Produce),
Puri POS scan errors (Snacks/Beverages), Supplier-B short-deliveries.

Note: all accuracy numbers are on synthetic data. The rule engine scores ~96% on flagged
anomalies and ~80% on all loss rows; the Random Forest scores ~88% on all loss rows.
