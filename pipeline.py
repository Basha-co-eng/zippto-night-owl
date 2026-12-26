"""Clean the data and answer everything. Usage: python pipeline.py <dataset.zip>"""
import io, json, sys, zipfile
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy import stats

LAUNCH, END = pd.Timestamp("2026-09-28"), pd.Timestamp("2026-11-23")  # 56 nights
START = pd.Timestamp("2026-08-03")
CITY = {"bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
        "mumbai": "Mumbai", "bombay": "Mumbai", "gurugram": "Gurugram",
        "gurgaon": "Gurugram", "hyderabad": "Hyderabad", "hyd": "Hyderabad"}
OUT = Path("outputs"); OUT.mkdir(exist_ok=True); Path("data").mkdir(exist_ok=True)
report = []

def show(title, obj):
    text = obj.to_string() if hasattr(obj, "to_string") else str(obj)
    report.append(f"\n## {title}\n{text}")

# ---------- load ----------
z = zipfile.ZipFile(r"C:\Users\slalu\Downloads\zippto_night_owl.zip")
def read(name):
    full = next(n for n in z.namelist() if n.endswith(name) and "__MACOSX" not in n)
    return z.read(full)
csv = lambda name: pd.read_csv(io.BytesIO(read(name)))
raw, stores, assign = csv("orders.csv"), csv("stores.csv"), csv("experiment_assignment.csv")
customers, rider = csv("customers.csv"), csv("cost_rider_by_hour.csv")
cost = json.loads(read("cost_sheet.json"))

# ---------- clean ----------
o = raw.copy()
variants = o.city.copy()
o["city"] = o.city.str.strip().str.lower().map(CITY)
assert o.city.notna().all(), "unmapped city spelling"
utc = o.created_at.str.endswith("Z")
ts = pd.to_datetime(o.created_at.str.replace("T", " ").str.rstrip("Z"))
o["ts"] = ts + pd.to_timedelta(np.where(utc, 330, 0), unit="min")  # UTC -> IST

exact = int(raw.duplicated().sum())
dup = o[o.order_id.duplicated(keep=False)]
differs = (dup.drop(columns="created_at").groupby("order_id").nunique(dropna=False) > 1).sum()
show("Columns that differ between copies of one order_id (after cleaning)", differs[differs > 0])
n_raw = len(o)
o = o.drop_duplicates("order_id", keep="first")
n_dup = n_raw - len(o)
test = o.is_test.astype(str).eq("True") | o.customer_id.eq("C_TEST_QA")
n_test = int(test.sum()); o = o[~test]

ref = o[o.status == "REFUNDED"].copy()
ref["parent"] = ref.order_id.str.replace("-R", "", regex=False)
ref_amt = ref.groupby("parent").gmv.sum().abs()
d = o[o.status == "DELIVERED"].copy()
d["refund"] = d.order_id.map(ref_amt).fillna(0.0)
orphans = int((~ref.parent.isin(d.order_id)).sum())

quality = pd.DataFrame([
    ("Duplicate order_id rows (all)", n_dup, "kept first copy"),
    ("  of which exact copies in raw file", exact, "included above"),
    ("Non-standard city spellings", int((~variants.isin(set(CITY.values()))).sum()), "mapped to 4 cities"),
    ("UTC timestamps (raw rows)", int(utc.sum()), "added 5h30m to get IST"),
    ("Test orders (after dedup)", n_test, "removed"),
    ("Refund rows (negative GMV)", len(ref), "linked to parent order"),
    ("Refunds with no delivered parent", orphans, "flagged"),
    ("Cancelled rows", int((o.status == "CANCELLED").sum()), "excluded"),
    ("Raw rows", n_raw, "before"),
    ("Clean delivered orders", len(d), "after"),
], columns=["issue", "rows", "fix"])
quality.to_csv(OUT / "data_quality.csv", index=False)
show("Data quality", quality)

# ---------- enrich and unit economics ----------
d["hour"] = d.ts.dt.hour
d["date"] = d.ts.dt.normalize()
d["week"] = (d.date - START).dt.days // 7 + 1
d["period"] = np.where(d.hour < 4, "night", "day")
d["since_launch"] = d.ts >= LAUNCH
d["hour_band"] = pd.cut(d.hour, [-1, 3, 9, 15, 21, 23],
    labels=["00-04 night", "04-10", "10-16", "16-22", "22-24"]).astype(str)
d["on_time"] = (d.delivered_minutes <= d.promised_minutes).astype(int)
d["net_revenue"] = cost["gross_margin_on_goods"] * (d.gmv - d.discount) + d.delivery_fee
d["rider_cost"] = d.hour.map(rider.set_index("hour").rider_cost_per_order)
d["packaging"] = cost["packaging_cost_per_order"]
d = d.merge(assign[["customer_id", "experiment_group"]], on="customer_id", how="left")

# night store cost: every enabled store, every night, pooled by city-week
enabled = stores[stores.night_enabled.astype(str) == "True"].groupby("city").size()
night = d.since_launch & (d.period == "night")
n_orders = d[night].groupby(["city", "week"]).size()
share = pd.Series({k: enabled[k[0]] * 7 * cost["night_store_cost_per_store_per_night_inr"] / n
                   for k, n in n_orders.items()})
d["store_cost"] = 0.0
keys = pd.MultiIndex.from_frame(d.loc[night, ["city", "week"]])
d.loc[night, "store_cost"] = share.reindex(keys).to_numpy()
d["margin"] = d.net_revenue - d.rider_cost - d.packaging - d.store_cost

post = d[d.since_launch]
assert (post.date < END).all(), f"orders after {END.date()}: check nights count"
total_store = enabled.sum() * (END - LAUNCH).days * cost["night_store_cost_per_store_per_night_inr"]
assert np.isclose(post.store_cost.sum(), total_store), "store cost does not reconcile"

def econ(by):
    g = post.groupby(by)
    t = g[["net_revenue", "rider_cost", "packaging", "store_cost", "margin"]].mean()
    t.insert(0, "orders", g.size())
    t["margin_after_refunds"] = t.margin - g.refund.mean()
    return t.round(2)
for by in (["period"], ["city", "period"], ["hour_band"], ["city", "hour_band"]):
    t = econ(by); name = "_".join(by)
    t.to_csv(OUT / f"unit_economics_{name}.csv"); show(f"Unit economics by {name}", t)
show("Night margin per order before store cost (by city)",
     (post.margin + post.store_cost)[post.period == "night"].groupby(post.city).mean().round(2))
show("Orders whose city differs from store city",
     int((d.city != d.store_id.map(stores.set_index("store_id").city)).sum()))

# ---------- the 12 questions (SQL) ----------
S = "FROM d WHERE since_launch"
Q = [
 ("Delivered orders after cleaning", "SELECT COUNT(*) AS orders FROM d"),
 ("Net GMV by city since launch", f"SELECT city, ROUND(SUM(gmv-refund),2) AS net_gmv {S} GROUP BY city ORDER BY 2 DESC"),
 ("Night share of orders (%)", f"SELECT ROUND(100.0*AVG((period='night')::INT),2) AS pct {S}"),
 ("AOV night vs day", f"SELECT period, ROUND(AVG(gmv),2) AS aov {S} GROUP BY period"),
 ("On-time % night vs day", f"SELECT period, ROUND(100.0*AVG(on_time),2) AS pct {S} GROUP BY period"),
 ("Contribution margin per order", f"SELECT period, ROUND(SUM(margin)/COUNT(*),2) AS margin {S} GROUP BY period"),
 ("City with most negative night margin", f"SELECT city, ROUND(AVG(margin),2) AS margin {S} AND period='night' GROUP BY city ORDER BY 2 LIMIT 1"),
 ("Night repeat rate (%)", f"SELECT ROUND(100.0*AVG((n>=2)::INT),2) AS pct FROM (SELECT customer_id, COUNT(*) AS n {S} AND period='night' GROUP BY 1)"),
 ("Refund rate % night vs day", f"SELECT period, ROUND(100.0*SUM(refund)/SUM(gmv),2) AS pct {S} GROUP BY period"),
 ("Duplicate rows removed", "SELECT COUNT(*)-COUNT(DISTINCT order_id) AS removed FROM raw"),
 ("Raw rows stamped in UTC", "SELECT COUNT(*) AS utc_rows FROM raw WHERE created_at LIKE '%Z'"),
 ("Night orders per assigned user and lift", """WITH n AS (SELECT customer_id, COUNT(*) AS k FROM d
WHERE since_launch AND period='night' GROUP BY 1),
g AS (SELECT a.experiment_group AS grp, SUM(COALESCE(n.k,0))*1.0/COUNT(*) AS per_user
FROM assign a LEFT JOIN n USING (customer_id) GROUP BY 1)
SELECT ROUND(f.per_user,4) AS free_delivery, ROUND(c.per_user,4) AS control,
ROUND(100*(f.per_user/c.per_user-1),2) AS lift_pct
FROM g f, g c WHERE f.grp='free_delivery' AND c.grp='control'"""),
]
con = duckdb.connect()
for name, df in (("d", d), ("raw", raw), ("assign", assign)):
    con.register(name, df)
md = ["# Answer table\n"]
for i, (title, sql) in enumerate(Q, 1):
    res = con.execute(sql).df()
    ans = "; ".join(", ".join(f"{c}={r[c]}" for c in res.columns) for r in res.to_dict("records"))
    md.append(f"### Q{i}. {title}\n**Answer:** {ans}\n\n```sql\n{sql}\n```\n")
    show(f"Q{i}. {title}", ans)
(OUT / "answers.md").write_text("\n".join(md), encoding="utf-8")

# ---------- experiment ----------
u = assign.merge(customers, on="customer_id", how="left").set_index("customer_id")
pre = d[~d.since_launch].groupby("customer_id")
u["pre_orders"] = pre.size(); u["pre_gmv"] = pre.gmv.sum()
pn = d[d.since_launch & (d.period == "night")]
pn = pn.assign(var_margin=pn.margin + pn.store_cost)
g = pn.groupby("customer_id")
u["night_orders"] = g.size(); u["gmv_sum"] = g.gmv.sum(); u["vm"] = g.var_margin.sum()
u["day_orders"] = post[post.period == "day"].groupby("customer_id").size()
u["all_margin"] = post.assign(m=post.margin + post.store_cost).groupby("customer_id").m.sum()
cols = ["pre_orders", "pre_gmv", "night_orders", "gmv_sum", "vm", "day_orders", "all_margin"]
u[cols] = u[cols].fillna(0)
u["converted"] = (u.night_orders > 0).astype(float)
T, C = u[u.experiment_group == "free_delivery"], u[u.experiment_group == "control"]

show("Sample ratio check p-value", round(stats.chisquare([len(T), len(C)]).pvalue, 4))
show("City balance p-value", round(stats.chi2_contingency(pd.crosstab(u.experiment_group, u.city))[1], 4))
u["signup_days"] = (LAUNCH - pd.to_datetime(u.signup_date)).dt.days
T, C = u[u.experiment_group == "free_delivery"], u[u.experiment_group == "control"]

def compare(col):
    a, b = T[col], C[col]
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    return (col, b.mean(), a.mean(), diff, diff - 1.96 * se, diff + 1.96 * se,
            stats.ttest_ind(a, b, equal_var=False).pvalue)

def ratio(num):  # per-order metric, delta method (users are the random unit)
    res = []
    for x in (C, T):
        r = x[num].sum() / x.night_orders.sum()
        e = x[num] - r * x.night_orders
        res.append((r, e.var() / len(x) / x.night_orders.mean() ** 2))
    diff = res[1][0] - res[0][0]; se = np.sqrt(res[0][1] + res[1][1])
    return (num + "_per_night_order", res[0][0], res[1][0], diff, diff - 1.96 * se,
            diff + 1.96 * se, 2 * stats.norm.sf(abs(diff / se)))

head = ["metric", "control", "free_delivery", "diff", "ci_low", "ci_high", "p"]
bal = pd.DataFrame([compare(c) for c in ("pre_orders", "pre_gmv", "signup_days")], columns=head)
eff = pd.DataFrame([compare(c) for c in ("converted", "night_orders", "day_orders", "vm", "all_margin")]
                   + [ratio("gmv_sum"), ratio("vm")], columns=head)
show("Balance before launch", bal.round(4)); show("Experiment effects", eff.round(4))
eff.to_csv(OUT / "experiment_effects.csv", index=False)
show("Delivery fee and promo discount on night orders, by group",
     pn.groupby("experiment_group")[["delivery_fee", "discount"]].mean().round(2))

# novelty: weekly lift, then early (wk 9-12) minus late (wk 13-16) per user
w = pn.groupby(["customer_id", "week"]).size().unstack(fill_value=0)
w = w.reindex(index=u.index, columns=range(9, 17), fill_value=0)
rows = []
for wk in range(9, 17):
    u["x"] = w[wk]
    T, C = u[u.experiment_group == "free_delivery"], u[u.experiment_group == "control"]
    r = compare("x"); rows.append((wk, r[1], r[2], 100 * (r[2] / r[1] - 1), r[4], r[5]))
weekly = pd.DataFrame(rows, columns=["week", "control", "free", "lift_pct", "ci_low", "ci_high"])
weekly.to_csv(OUT / "experiment_weekly.csv", index=False); show("Weekly lift", weekly.round(4))
u["late_minus_early"] = w[[13, 14, 15, 16]].sum(axis=1) - w[[9, 10, 11, 12]].sum(axis=1)
T, C = u[u.experiment_group == "free_delivery"], u[u.experiment_group == "control"]
show("Novelty test (change in effect, late minus early)",
     pd.DataFrame([compare("late_minus_early")], columns=head).round(4))

# ---------- bonus ----------
nu = set(pn.customer_id)
b = d[d.period == "day"].groupby(["customer_id", "since_launch"]).size().unstack(fill_value=0)
b = b.reindex(index=u.index, columns=[False, True], fill_value=0)
b.columns = ["before_launch", "since_launch"]
b["night_user"] = b.index.isin(nu)
show("Bonus: day orders per user, before vs after launch", b.groupby("night_user")[["before_launch", "since_launch"]].mean().round(3))
daily = pn.groupby("date").size().reindex(pd.date_range(LAUNCH, END - pd.Timedelta(days=1)), fill_value=0)
def forecast(hist, days):
    means = hist.tail(28).groupby(hist.tail(28).index.dayofweek).mean()
    return pd.Series([means[x.dayofweek] for x in days], index=days)
test_days = daily.index[-7:]
mape = (abs(forecast(daily[:-7], test_days) - daily[-7:]) / daily[-7:]).mean() * 100
fc = forecast(daily, pd.date_range(END, periods=28)).round(0)
fc.rename("night_orders").to_csv(OUT / "night_forecast.csv")
show("Bonus: forecast backtest error on last week (%)", round(mape, 1))
show("Bonus: next 4 weeks total night orders", int(fc.sum()))
show("Date range (IST)", f"{d.ts.min()} to {d.ts.max()}")

keep = ["order_id", "customer_id", "store_id", "city", "ts", "date", "week", "hour", "hour_band",
        "period", "experiment_group", "gmv", "discount", "delivery_fee", "refund", "on_time",
        "net_revenue", "rider_cost", "packaging", "store_cost", "margin"]
d[keep].to_parquet("data/dashboard.parquet", index=False)
(OUT / "results.txt").write_text("\n".join(report), encoding="utf-8")
print("\n".join(report))
