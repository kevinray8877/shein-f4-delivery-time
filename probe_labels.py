"""Label-completeness probe (run BEFORE the knowable-day refactor).

Three checks from the review:
  1. per pay_date: n, y p50/p90/p97 — does the tail get systematically
     shorter near the Sep 20 snapshot?
  2. sign_time: how many labels fall after the data cutoff?
  3. per carrier: q90 full vs dropping the last 7/14 days of pay.

Decision rule: if the late-pay tail is clearly shorter AND sign_time piles
up near the cutoff, enable drop-tail-days for quantile fitting.
"""
import pandas as pd
import numpy as np

df = pd.read_csv("train_sample.csv", usecols=["pay_time", "issue_time", "sign_time",
                                              "y_total_hours", "lgs_company_nm"])
df["pay_time"] = pd.to_datetime(df["pay_time"])
df["sign_time"] = pd.to_datetime(df["sign_time"])
df["pay_date"] = df["pay_time"].dt.normalize()
df["sign_date"] = df["sign_time"].dt.normalize()

print("== 1. daily y tail by pay_date (last 12 days vs mid-Aug baseline) ==")
daily = df.groupby("pay_date")["y_total_hours"].agg(
    n="size", p50=lambda s: s.quantile(0.50), p90=lambda s: s.quantile(0.90),
    p97=lambda s: s.quantile(0.97), p99=lambda s: s.quantile(0.99),
    mean="mean").round(1)
base = df[(df["pay_date"] >= "2026-08-15") & (df["pay_date"] <= "2026-08-31")]
print("baseline Aug 15-31: n=%d p50=%.1f p90=%.1f p97=%.1f p99=%.1f mean=%.1f" % (
    len(base), base["y_total_hours"].quantile(0.5), base["y_total_hours"].quantile(0.9),
    base["y_total_hours"].quantile(0.97), base["y_total_hours"].quantile(0.99),
    base["y_total_hours"].mean()))
print(daily.loc["2026-09-09":"2026-09-20"].to_string())

print("\n== 2. sign_time vs cutoff ==")
print("latest sign_time:", df["sign_time"].max())
print("sign after 2026-09-20:", int((df["sign_date"] > "2026-09-20").sum()),
      " after 2026-10-01:", int((df["sign_date"] > "2026-10-01").sum()),
      " after 2026-10-20:", int((df["sign_date"] > "2026-10-20").sum()))
print("pay Sep 18-20 rows:", int(((df["pay_date"] >= "2026-09-18")).sum()),
      " of which signed after Oct 20:",
      int(((df["pay_date"] >= "2026-09-18") & (df["sign_date"] > "2026-10-20")).sum()))

print("\n== 3. per-carrier q90: full vs drop last 7/14d of pay ==")
cutoff = pd.Timestamp("2026-09-10")
fit = df[df["pay_date"] <= cutoff]
for c, sub in fit.groupby("lgs_company_nm"):
    q90_full = sub["y_total_hours"].quantile(0.90)
    q90_d7 = sub[sub["pay_date"] <= cutoff - pd.Timedelta(days=7)]["y_total_hours"].quantile(0.90)
    q90_d14 = sub[sub["pay_date"] <= cutoff - pd.Timedelta(days=14)]["y_total_hours"].quantile(0.90)
    q97_full = sub["y_total_hours"].quantile(0.97)
    q97_d7 = sub[sub["pay_date"] <= cutoff - pd.Timedelta(days=7)]["y_total_hours"].quantile(0.97)
    print(f"  {c}: n={len(sub):6d} q90 {q90_full:6.1f} -> d7 {q90_d7:6.1f} / d14 {q90_d14:6.1f} | "
          f"q97 {q97_full:6.1f} -> d7 {q97_d7:6.1f}")
