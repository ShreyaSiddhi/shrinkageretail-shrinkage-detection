"""Retail AI Assistant: answers manager questions from the analysed shrinkage data.
Rule-based (no external API): every number in an answer is computed from the dataframe."""
import re
import pandas as pd
from engine import CAUSES, LABELS

STEPS = {
    "theft": ["Verify physical stock of high-value items against system records.",
              "Review unusual transactions: voids, discounts and after-hours activity.",
              "Check CCTV and door-access logs for the peak theft hours.",
              "Move high-value items to a secured shelf or behind the counter."],
    "spoilage": ["Verify physical stock and remove expired items now.",
                 "Cut order quantities for fast-expiring items.",
                 "Apply FEFO (first-expiry, first-out) and mark down near-expiry stock.",
                 "Check cold-chain temperature logs for the affected shelves."],
    "supplier": ["Verify physical stock at the dock against the supplier invoice.",
                 "Compare GRN (goods received) with invoice quantities for each delivery.",
                 "Raise a short-delivery claim with the supplier, with evidence.",
                 "Track supplier fill-rate every month."],
    "billing": ["Verify physical stock against POS sales for the affected counters.",
                "Audit scanning errors and voids by cashier and counter.",
                "Retrain cashiers on the affected counters.",
                "Reconcile POS sales with stock counts daily."],
    "damage": ["Verify physical stock and inspect storage and handling areas.",
               "Record damage at the time it happens, with a reason code.",
               "Review shelf stacking and receiving practices."],
}
SUGGESTIONS = ["Which store has the highest inventory loss?", "What should I do to reduce this loss?",
               "When is theft happening?", "Give me a summary"]
WELCOME = ("Hello! I'm your Retail AI Assistant. I answer from the data currently selected in the dashboard. "
           "Try: *Which store has the highest inventory loss?*, *Why is Cuttack losing stock?*, "
           "*Which category loses the most?*, *When is theft happening?* or *What should I do to reduce this loss?*")
_SKIP = {"bhubaneswar", "road", "nagar", "bazar"}


def inr(x):
    return f"₹{x:,.0f}"


def cause_totals(d):
    return pd.Series({c: d[f"inr_{c}"].sum() for c in CAUSES}).sort_values(ascending=False)


def match_store(q, d):
    for s in d.store.unique():
        toks = [t for t in re.split(r"[-\s]+", s.lower()) if len(t) > 3 and t not in _SKIP]
        if any(t in q for t in toks):
            return s
    return None


def _steps_text(cause, scope):
    lines = "\n".join(f"{i}. {t}" for i, t in enumerate(STEPS[cause], 1))
    return f"To reduce {LABELS[cause].lower()} {scope}:\n\n{lines}"


def store_report(d, store, ctx):
    s = d[d.store == store]
    cat = s.groupby("category").shrink_value.sum().sort_values(ascending=False)
    ct = cause_totals(s)
    top_cat, top_cause = cat.index[0], ct.index[0]
    ctx.update(store=store, category=top_cat, cause=top_cause)
    return (f"**{store}** lost an estimated **{inr(s.shrink_value.sum())}** in the selected period "
            f"({s.shrink_value.sum() / d.shrink_value.sum() * 100:.0f}% of all stores).\n\n"
            f"The biggest problem category is **{top_cat}** ({inr(cat.iloc[0])}). "
            f"The leading cause is **{LABELS[top_cause].lower()}** ({inr(ct.iloc[0])}).\n\n"
            + _steps_text(top_cause, f"at {store}"))


def answer(q, d, ctx):
    """Return (answer_text, ctx). ctx remembers the last store/category/cause discussed."""
    ql = q.lower().strip()
    if d.empty or d.shrink_value.sum() == 0:
        return "There is no shrinkage in the selected data, so there is nothing to analyse.", ctx
    named = match_store(ql, d)
    has = lambda *w: any(x in ql for x in w)

    if has("reduce", "what should", "what can i do", "recommend", "prevent", "fix", "action", "next step", "how to stop"):
        cause = ctx.get("cause") or cause_totals(d).index[0]
        scope = f"at {ctx['store']}" if ctx.get("store") else "across your stores"
        extra = f" with **{ctx['category']}**" if ctx.get("category") else ""
        return _steps_text(cause, scope) + ("\n\nPriority: start" + extra + "." if extra else ""), ctx

    if has("categor"):
        base = d[d.store == (named or ctx.get("store"))] if (named or "this store" in ql) and (named or ctx.get("store")) else d
        cat = base.groupby("category").shrink_value.sum().sort_values(ascending=False)
        ctx["category"] = cat.index[0]
        lines = "\n".join(f"- {c}: {inr(v)}" for c, v in cat.head(3).items())
        return f"Categories with the highest shrinkage:\n\n{lines}\n\nStart with **{cat.index[0]}**.", ctx

    if has("sku", "product", "item"):
        top = (d.groupby(["store", "sku", "category"]).shrink_value.sum().sort_values(ascending=False).head(5))
        lines = "\n".join(f"- {sku} ({cat}) at {st}: {inr(v)}" for (st, sku, cat), v in top.items())
        return f"Top 5 loss-making products:\n\n{lines}", ctx

    if named and not has("highest", "most", "worst"):
        return store_report(d, named, ctx), ctx

    if has("theft", "steal", "stolen", "pilfer", "night", "hour", "when", "timeline"):
        th = d[d.inr_theft > 0]
        if th.empty:
            return "No theft-attributed loss in the selected data.", ctx
        by = th.groupby("store").inr_theft.sum().sort_values(ascending=False)
        ctx.update(store=by.index[0], cause="theft")
        txt = (f"Theft is highest at **{by.index[0]}** ({inr(by.iloc[0])}), "
               f"{by.iloc[0] / th.inr_theft.sum() * 100:.0f}% of all theft loss.")
        if "incident_hour" in th.columns and th.incident_hour.notna().any():
            h = th.dropna(subset=["incident_hour"])
            night = h[(h.incident_hour >= 21) | (h.incident_hour <= 5)].inr_theft.sum() / h.inr_theft.sum()
            peak = int(h.groupby("incident_hour").inr_theft.sum().idxmax())
            txt += f" About **{night * 100:.0f}%** happens between 9 pm and 5 am, peaking around **{peak:02d}:00**."
        else:
            txt += " See the Theft timeline tab for the trend over time."
        return txt + "\n\nAsk me *what should I do* for the action plan.", ctx

    if has("spoil", "expir", "waste", "perish", "cold"):
        s = d.groupby("store").inr_spoilage.sum().sort_values(ascending=False)
        c = d.groupby("category").inr_spoilage.sum().sort_values(ascending=False)
        ctx.update(store=s.index[0], category=c.index[0], cause="spoilage")
        return (f"Spoilage loss is highest at **{s.index[0]}** ({inr(s.iloc[0])}), mostly in **{c.index[0]}**. "
                "Ask me *what should I do* for the action plan."), ctx

    if has("supplier", "vendor", "delivery", "short"):
        if "supplier" in d.columns:
            s = d.groupby("supplier").inr_supplier.sum().sort_values(ascending=False)
            ctx["cause"] = "supplier"
            return (f"Short-delivery loss is highest for **{s.index[0]}** ({inr(s.iloc[0])}), "
                    f"out of {inr(s.sum())} in total. Ask me *what should I do* for the action plan."), ctx

    if has("pos", "billing", "scan", "void", "cashier"):
        s = d.groupby("store").inr_billing.sum().sort_values(ascending=False)
        ctx.update(store=s.index[0], cause="billing")
        return (f"POS and billing-error loss is highest at **{s.index[0]}** ({inr(s.iloc[0])}). "
                "Ask me *what should I do* for the action plan."), ctx

    if has("cause", "why", "reason", "breakdown", "split"):
        ct = cause_totals(d)
        ctx["cause"] = ct.index[0]
        lines = "\n".join(f"- {LABELS[c]}: {inr(v)} ({v / ct.sum() * 100:.0f}%)" for c, v in ct.items())
        return f"Loss by cause:\n\n{lines}", ctx

    if has("highest", "most", "worst", "which store", "top store", "biggest"):
        by = d.groupby("store").shrink_value.sum().sort_values(ascending=False)
        return store_report(d, by.index[0], ctx).replace(
            f"**{by.index[0]}** lost", f"Based on the selected data, **{by.index[0]}** has the highest estimated shrinkage: it lost", 1), ctx

    if has("summary", "overview", "total", "how much", "overall", "report"):
        ct = cause_totals(d)
        by = d.groupby("store").shrink_value.sum().sort_values(ascending=False)
        sales = (d.pos_sold * d.price).sum()
        ctx.update(store=by.index[0], cause=ct.index[0])
        return (f"Total shrinkage is **{inr(d.shrink_value.sum())}** ({d.shrink_value.sum() / sales * 100:.2f}% of sales). "
                f"The worst store is **{by.index[0]}** and the leading cause is **{LABELS[ct.index[0]].lower()}**. "
                f"There are {int(d.anomaly.sum())} flagged anomalies."), ctx

    return ("I can answer questions about the highest-loss store, categories, products, causes (theft, spoilage, "
            "supplier, billing), theft timing and what to do next. Try: *Which store has the highest inventory loss?*"), ctx


def render_assistant(view):
    import streamlit as st
    st.subheader("Retail AI Assistant")
    if "chat" not in st.session_state:
        st.session_state.chat = [("assistant", WELCOME)]
        st.session_state.ctx = {}
    cols = st.columns(len(SUGGESTIONS) + 1)
    pending = None
    for i, q in enumerate(SUGGESTIONS):
        if cols[i].button(q, key=f"sug{i}"):
            pending = q
    if cols[-1].button("Clear chat"):
        st.session_state.chat, st.session_state.ctx = [("assistant", WELCOME)], {}
    question = st.chat_input("Ask about your inventory losses...") or pending
    if question:
        text, st.session_state.ctx = answer(question, view, st.session_state.ctx)
        st.session_state.chat += [("user", question), ("assistant", text)]
    for role, text in st.session_state.chat:
        with st.chat_message(role):
            st.markdown(text)
