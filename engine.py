"""Detection (Isolation Forest + z-score) and loss attribution (rule engine)."""
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest

CAUSES = ["supplier", "billing", "spoilage", "theft", "damage"]
LABELS = {"supplier": "Supplier short-delivery", "billing": "POS / billing error",
          "spoilage": "Spoilage / expiry", "theft": "Theft / pilferage", "damage": "Damage / unexplained"}
ACTIONS = {"supplier": "Raise a claim with the supplier and enforce GRN checks at the dock.",
           "billing": "Audit POS scanning and voids; retrain cashiers on this counter.",
           "spoilage": "Cut order quantity, apply FEFO and mark down near-expiry stock.",
           "theft": "Move to secured shelf or counter, review CCTV and night-shift access.",
           "damage": "Inspect handling and storage; record damage at the time it occurs."}


def add_shrinkage(df):
    df = df.copy()
    df["shrink_qty"] = (df.expected_close - df.physical_close).clip(lower=0)
    df["shrink_value"] = df.shrink_qty * df.cost
    df["shrink_pct"] = df.shrink_qty / (df.opening + df.invoiced_qty).replace(0, np.nan)
    df["supplier_gap"] = df.invoiced_qty - df.received_qty
    return df.fillna({"shrink_pct": 0})


def detect(df, contamination=0.02):
    """Flag anomalous store-SKU-days: Isolation Forest + per-SKU robust z-score."""
    feats = ["shrink_qty", "shrink_pct", "supplier_gap", "void_count", "near_expiry_qty", "night_flag"]
    iso = IsolationForest(n_estimators=150, contamination=contamination, random_state=0)
    df["iso_flag"] = iso.fit_predict(df[feats]) == -1
    g = df.groupby(["store", "sku"]).shrink_qty
    med, mad = g.transform("median"), g.transform(lambda x: (x - x.median()).abs().median())
    df["zscore"] = 0.6745 * (df.shrink_qty - med) / mad.replace(0, 1)
    df["anomaly"] = df.shrink_qty.gt(0) & (df.iso_flag | (df.zscore > 3.5))
    return df


def attribute(df):
    """Split each shrink_qty across causes using evidence from independent data sources."""
    r = df.shrink_qty.copy()
    parts = {}
    parts["supplier"] = np.minimum(r, df.supplier_gap); r = r - parts["supplier"]
    parts["billing"] = np.where(df.void_count >= 2, np.minimum(r, df.void_count / 0.7), 0); r = r - parts["billing"]
    parts["spoilage"] = np.where(df.perishable, np.minimum(r, df.near_expiry_qty), 0); r = r - parts["spoilage"]
    theft_prone = (df.category == "Personal Care") | (df.price >= 250) | (df.night_flag == 1)
    parts["theft"] = np.where(theft_prone, r, 0)
    parts["damage"] = r - parts["theft"]
    for c in CAUSES:
        df[f"qty_{c}"] = parts[c]
        df[f"inr_{c}"] = parts[c] * df.cost
    qty = df[[f"qty_{c}" for c in CAUSES]]
    df["pred_cause"] = np.where(df.shrink_qty > 0, qty.idxmax(axis=1).str.replace("qty_", ""), "none")
    df["confidence"] = np.where(df.shrink_qty > 0, qty.max(axis=1) / df.shrink_qty.replace(0, np.nan), 0)
    return df


def build_alerts(df, top=15):
    """Aggregate anomalies by store-SKU-cause over the period into ranked, actionable alerts."""
    a = df[df.anomaly & (df.pred_cause != "none")]
    g = (a.groupby(["store", "sku", "category", "pred_cause"])
          .agg(loss_inr=("shrink_value", "sum"), events=("anomaly", "sum"), confidence=("confidence", "mean"))
          .reset_index().sort_values("loss_inr", ascending=False).head(top))
    g["cause"] = g.pred_cause.map(LABELS)
    g["action"] = g.pred_cause.map(ACTIONS)
    g["alert"] = ("[" + g.store + "] " + g.sku + " (" + g.category + "): Rs " + g.loss_inr.round(0).astype(int).astype(str)
                  + " lost, " + (g.confidence * 100).round(0).astype(int).astype(str) + "% likely " + g.cause.str.lower())
    return g


def run(df):
    return attribute(detect(add_shrinkage(df)))


def evaluate(df):
    a = df[df.anomaly & (df.true_cause != "none")]
    return (a.pred_cause == a.true_cause).mean(), len(a)
