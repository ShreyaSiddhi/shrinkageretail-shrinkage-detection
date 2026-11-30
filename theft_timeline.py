"""Theft timeline tab for the shrinkage dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st


def render_theft_timeline(view: pd.DataFrame) -> None:
    """Draw the theft timeline charts for the (already filtered) analysed dataframe."""
    th = view[view.inr_theft > 0]
    if th.empty:
        st.info("No theft-attributed losses in the selected stores and dates.")
        return

    st.subheader("When is theft happening?")

    # 1. Weekly theft loss per store
    weekly = th.groupby([pd.Grouper(key="date", freq="W"), "store"]).inr_theft.sum().reset_index()
    st.plotly_chart(px.line(weekly, x="date", y="inr_theft", color="store", markers=True,
                            title="Weekly theft loss by store (Rs)"), use_container_width=True)

    # 2. Cumulative theft loss per store
    daily = th.groupby(["date", "store"]).inr_theft.sum().reset_index().sort_values("date")
    daily["cumulative"] = daily.groupby("store").inr_theft.cumsum()
    st.plotly_chart(px.line(daily, x="date", y="cumulative", color="store",
                            title="Cumulative theft loss (Rs)"), use_container_width=True)

    # 3. Time-of-day pattern (needs an incident_hour column, 0-23)
    if "incident_hour" in th.columns and th.incident_hour.notna().any():
        hrs = (th.dropna(subset=["incident_hour"]).groupby("incident_hour").inr_theft.sum()
                 .reindex(range(24), fill_value=0).reset_index())
        hrs.columns = ["hour", "loss_inr"]
        st.plotly_chart(px.bar(hrs, x="hour", y="loss_inr", title="Theft loss by hour of day (Rs)"),
                        use_container_width=True)
    else:
        st.caption("Add an incident_hour column (0-23) to your CSV to see the time-of-day pattern.")

    # 4. Hotspot table
    st.subheader("Theft hotspots: first and last seen")
    spots = (th.groupby(["store", "sku", "category"])
               .agg(first_seen=("date", "min"), last_seen=("date", "max"),
                    incidents=("inr_theft", "size"), loss_inr=("inr_theft", "sum"))
               .reset_index().sort_values("loss_inr", ascending=False).head(15))
    st.dataframe(spots, use_container_width=True)