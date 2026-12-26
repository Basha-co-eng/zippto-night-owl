import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Zippto Night Owl", layout="wide")
load = st.cache_data(lambda: pd.read_parquet("data/dashboard.parquet"))
d = load()
st.title("Zippto Night Owl: does night delivery pay?")

f = d
for col, label in [("city", "City"), ("hour_band", "Hour band"),
                   ("week", "Week (9 = launch)"), ("experiment_group", "Experiment group")]:
    pick = st.sidebar.multiselect(label, sorted(d[col].dropna().unique()))
    if pick:
        f = f[f[col].isin(pick)]
if f.empty:
    st.warning("No orders match these filters.")
    st.stop()

def metrics(x):
    per_user = x.groupby("customer_id").size()
    return {"Orders": len(x), "GMV (₹)": x.gmv.sum(), "AOV (₹)": x.gmv.mean(),
            "Margin per order (₹)": x.margin.mean(),
            "Repeat rate (%)": 100 * (per_user >= 2).mean(),
            "On-time (%)": 100 * x.on_time.mean()}

for box, (name, value) in zip(st.columns(6), metrics(f).items()):
    box.metric(name, f"{value:,.0f}" if name in ("Orders", "GMV (₹)") else f"{value:,.2f}")

choice = st.selectbox("Chart metric", list(metrics(f)))
weekly = pd.DataFrame([{"week": w, "period": p, choice: metrics(x)[choice]}
                       for (w, p), x in f.groupby(["week", "period"])])
st.altair_chart(alt.Chart(weekly).mark_line(point=True).encode(
    x="week:O", y=alt.Y(field=choice, type="quantitative"),
    color="period:N"), width="stretch")

st.subheader("Drill-down: city → store → orders")
table = lambda x, by: pd.DataFrame({k: metrics(g) for k, g in x.groupby(by)}).T.round(2)
st.dataframe(table(f, "city"), width="stretch")
city = st.selectbox("City", sorted(f.city.unique()))
c = f[f.city == city]
st.dataframe(table(c, "store_id"), width="stretch")
store = st.selectbox("Store", sorted(c.store_id.unique()))
st.dataframe(c[c.store_id == store].sort_values("ts", ascending=False).head(500),
             width="stretch", hide_index=True)
st.caption("Cleaned delivered orders, IST. Night store cost is spread over each city-week's night orders. "
           "Repeat rate = share of customers with 2+ orders in the current selection.")
