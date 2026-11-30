"""Retail Shrinkage Detection & Loss Attribution - Streamlit dashboard (TX-MGT-01)."""
import os, pandas as pd, plotly.express as px, streamlit as st
import db
from engine import CAUSES, LABELS, run, build_alerts, evaluate

st.set_page_config(page_title="Shrinkage Intelligence", layout="wide")


@st.cache_data
def load(file=None):
    if file is not None:                                  # user's own CSV
        return run(pd.read_csv(file, parse_dates=["date"]))
    if db.exists():                                       # processed results in SQLite
        return db.load()
    if not os.path.exists("retail_data.csv"):
        import generate_data
        generate_data.simulate().to_csv("retail_data.csv", index=False)
    df = run(pd.read_csv("retail_data.csv", parse_dates=["date"]))
    db.save(df)
    return df


st.title("Retail Inventory Shrinkage: Detection and Loss Attribution")
up = st.sidebar.file_uploader("Upload your own CSV (same columns), or use demo data", type="csv")
df = load(up)
stores = st.sidebar.multiselect("Stores", sorted(df.store.unique()), default=sorted(df.store.unique()))
picked = st.sidebar.date_input("Date range", (df.date.min().date(), df.date.max().date()))
if not isinstance(picked, (list, tuple)) or len(picked) != 2:
    st.info("Pick both a start and an end date in the sidebar to continue.")
    st.stop()
d0, d1 = picked
view = df[df.store.isin(stores) & df.date.between(pd.Timestamp(d0), pd.Timestamp(d1))]

sales = (view.pos_sold * view.price).sum()
loss = view.shrink_value.sum()
acc, n = evaluate(view)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sales (Rs)", f"{sales:,.0f}")
c2.metric("Shrinkage (Rs, at cost)", f"{loss:,.0f}")
c3.metric("Shrinkage % of sales", f"{loss / max(sales, 1) * 100:.2f}%")
c4.metric("Attribution accuracy*", f"{acc * 100:.0f}%")
st.caption("*Checked against the hidden true causes injected into the synthetic demo data.")

t1, t2, t3, t4 = st.tabs(["Overview", "Loss by cause", "Alerts and actions", "Drill-down"])

with t1:
    heat = view.pivot_table(index="store", columns="category", values="shrink_value", aggfunc="sum")
    st.plotly_chart(px.imshow(heat, text_auto=".0f", aspect="auto", color_continuous_scale="Reds",
                              title="Shrinkage (Rs) by store and category"), use_container_width=True)
    trend = view.groupby(pd.Grouper(key="date", freq="W")).shrink_value.sum().reset_index()
    st.plotly_chart(px.line(trend, x="date", y="shrink_value", markers=True, title="Weekly shrinkage (Rs)"),
                    use_container_width=True)

with t2:
    tot = pd.Series({LABELS[c]: view[f"inr_{c}"].sum() for c in CAUSES})
    a, b = st.columns(2)
    a.plotly_chart(px.pie(values=tot.values, names=tot.index, hole=.45, title="Loss by cause (Rs)"),
                   use_container_width=True)
    bycs = view.groupby("store")[[f"inr_{c}" for c in CAUSES]].sum()
    bycs.columns = [LABELS[c] for c in CAUSES]
    b.plotly_chart(px.bar(bycs, barmode="stack", title="Cause mix per store (Rs)"), use_container_width=True)

with t3:
    alerts = build_alerts(view, top=20)
    st.subheader("Top alerts, ranked by Rs impact")
    for _, r in alerts.head(8).iterrows():
        st.error(f"**{r.alert}**\n\nSuggested action: {r.action}")
    st.dataframe(alerts[["store", "sku", "category", "cause", "loss_inr", "events", "confidence", "action"]],
                 use_container_width=True)
    st.download_button("Download alerts CSV", alerts.to_csv(index=False), "alerts.csv")

with t4:
    s = st.selectbox("Store", sorted(view.store.unique()))
    k = st.selectbox("SKU", sorted(view[view.store == s].sku.unique()))
    one = view[(view.store == s) & (view.sku == k)]
    fig = px.bar(one, x="date", y="shrink_qty", color="pred_cause", title=f"{k} at {s}: daily shrinkage (units)")
    st.plotly_chart(fig, use_container_width=True)
    cols = ["date", "expected_close", "physical_close", "shrink_qty", "pred_cause",
            "confidence", "void_count", "near_expiry_qty", "supplier_gap"]
    mask = one["anomaly"].astype(bool).to_numpy()
    flagged = one.loc[mask, cols]
    if flagged.empty:
        st.info("No anomalies flagged for this store and SKU.")
    else:
        st.dataframe(flagged, use_container_width=True)
