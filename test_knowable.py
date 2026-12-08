"""Brute-force verification of the knowable-day history lookups.

Rule under test (day granularity): a fit row's label contributes to a
target row's history iff sign_date <= decision_date - 1, where
sign_date = (pay_time + y).normalize() and decision_date =
issue_time.normalize(). Stage durations contribute iff the stage's own
completion day <= decision_date - 1. Same-day signings are excluded.

Checks:
  1. synthetic hand-built frame: expanding / trailing / stage / TE vs loops.
  2. real sample: 200 random rows, pipeline vs brute force (must be 100%).
  3. leakage property: no history value uses a label with sign_date >
     decision_date - 1 (implied by 2, asserted directly on counts).
  4. legacy paydate mode still builds and runs (comparison path only).
"""
import numpy as np
import pandas as pd

import model as M

FAIL = []


def check(name, got, want, tol=1e-6):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    ok = np.isclose(got, want, rtol=tol, atol=1e-9, equal_nan=True)
    n_bad = int((~ok).sum())
    if n_bad:
        idx = np.where(~ok)[0][:5]
        FAIL.append(f"{name}: {n_bad}/{len(got)} mismatch, e.g. rows {idx}: "
                    f"got {got[idx]}, want {want[idx]}")
        print(f"  FAIL {name}: {n_bad}/{len(got)} mismatch")
    else:
        print(f"  ok   {name}: {len(got)}/{len(got)} match")


def brute_car(fit, tgt_row, window=None):
    """Brute-force carrier expanding (window=None) or trailing mean/count."""
    D = tgt_row["decision_date"]
    lo = D - pd.Timedelta(days=window) if window else pd.Timestamp("2000-01-01")
    hi = D - pd.Timedelta(days=1)
    sub = fit[(fit["lgs_company_nm"] == tgt_row["lgs_company_nm"]) &
              (fit["sign_date"] >= lo) & (fit["sign_date"] <= hi)]
    return sub["y_total_hours"].mean(), len(sub)


def brute_stage(fit, tgt_row, stage_col, dur_col):
    D = tgt_row["decision_date"]
    hi = D - pd.Timedelta(days=1)
    sub = fit[(fit["lgs_company_nm"] == tgt_row["lgs_company_nm"]) &
              fit[dur_col].notna() &
              (pd.to_datetime(fit[stage_col]).dt.normalize() <= hi)]
    return sub[dur_col].mean(), len(sub)


def brute_te(fit, tgt_row, key_col):
    D = tgt_row["decision_date"]
    hi = D - pd.Timedelta(days=1)
    sub = fit[(fit[key_col] == tgt_row[key_col]) & (fit["sign_date"] <= hi)]
    if len(sub) == 0:
        return np.nan, 0
    return np.log(sub["y_total_hours"].clip(lower=1.0)).mean(), len(sub)


# ---------------------------------------------------------------- 1. synthetic
print("== 1. synthetic ==")
syn = pd.DataFrame([
    # pkg, carrier, state, pay, issue, y(h) -> sign_date
    ("P01", "LSP_0006", "CA", "2026-08-01 08:00", "2026-08-01 09:00", 100),   # sign Aug 05
    ("P02", "LSP_0006", "CA", "2026-08-02 08:00", "2026-08-02 09:00", 200),   # sign Aug 10
    ("P03", "LSP_0006", "NY", "2026-08-03 08:00", "2026-08-04 09:00", 50),    # sign Aug 05
    ("P04", "LSP_0002", "CA", "2026-08-01 08:00", "2026-08-01 10:00", 300),   # sign Aug 13
    ("P05", "LSP_0006", "CA", "2026-08-05 08:00", "2026-08-06 09:00", 24),    # sign Aug 06
    ("P06", "LSP_0006", "CA", "2026-08-06 08:00", "2026-08-07 09:00", 500),   # sign Aug 27
])
syn.columns = ["pkg_no", "lgs_company_nm", "shpp_prvn_nm", "pay_time", "issue_time", "y_total_hours"]
for c in M.DECISION_COLS:
    if c not in syn.columns:
        syn[c] = "X" if c not in ("pkg_goods_cnt", "weight") else 1
syn["pkg_goods_cnt"] = 1
syn["weight"] = 1.0
syn["shpp_city_nm"] = "CITY"
syn["shpp_post_no"] = "10001"
syn["stk_cate_tp_nm"] = "CAT"
syn["shpp_chnl"] = "CH"
for c in ("goods_send_time", "takeoff_time", "customs_clear_time", "accept_time"):
    syn[c] = pd.to_datetime(syn["issue_time"]) + pd.Timedelta(hours=10)
syn["pay_time"] = pd.to_datetime(syn["pay_time"])
syn["issue_time"] = pd.to_datetime(syn["issue_time"])
syn = M.add_time_features(syn)
syn = M.add_stage_durations(syn)
lk = M.build_lookups(syn, history_mode="knowable")

# targets: decision dates that straddle sign dates (same-day must be excluded)
tgt = pd.DataFrame([
    ("T1", "LSP_0006", "CA", "2026-08-05 08:00", "2026-08-05 09:00"),  # D=Aug05: known<=Aug04: none
    ("T2", "LSP_0006", "CA", "2026-08-06 08:00", "2026-08-06 09:00"),  # D=Aug06: known<=Aug05: P01,P03
    ("T3", "LSP_0006", "CA", "2026-08-11 08:00", "2026-08-11 09:00"),  # D=Aug11: +P02,P05
    ("T4", "LSP_0002", "CA", "2026-08-14 08:00", "2026-08-14 09:00"),  # D=Aug14: +P04
    ("T5", "LSP_0006", "CA", "2026-08-05 08:00", "2026-08-07 09:00"),  # pay Aug05, issue Aug07: D=Aug07
])
tgt.columns = ["pkg_no", "lgs_company_nm", "shpp_prvn_nm", "pay_time", "issue_time"]
for c in M.DECISION_COLS:
    if c not in tgt.columns:
        tgt[c] = "X" if c not in ("pkg_goods_cnt", "weight") else 1
tgt["pkg_goods_cnt"] = 1
tgt["weight"] = 1.0
tgt["shpp_city_nm"] = "CITY"
tgt["shpp_post_no"] = "10001"
tgt["stk_cate_tp_nm"] = "CAT"
tgt["shpp_chnl"] = "CH"
tgt["pay_time"] = pd.to_datetime(tgt["pay_time"])
tgt["issue_time"] = pd.to_datetime(tgt["issue_time"])
tgt = M.add_time_features(tgt)

# brute force on the synthetic fit frame (needs sign_date)
fit_s = syn.copy()
fit_s["sign_date"] = (fit_s["pay_time"] + pd.to_timedelta(fit_s["y_total_hours"], unit="h")).dt.normalize()
exp = lk["car"].expanding(tgt)
tr7 = lk["car"].trailing(tgt, 7)
st = lk["stage"].expanding(tgt)
te = lk["te_state"].expanding(tgt)
want_mean, want_cnt, want_tr7, want_tr7c, want_st, want_te, want_tec = [], [], [], [], [], [], []
for _, r in tgt.iterrows():
    m, c = brute_car(fit_s, r)
    want_mean.append(m); want_cnt.append(c)
    m7, c7 = brute_car(fit_s, r, window=7)
    want_tr7.append(m7); want_tr7c.append(c7)
    ms, _ = brute_stage(fit_s, r, "goods_send_time", "dur_goods_send")
    want_st.append(ms)
    mt, ct = brute_te(fit_s, r, "shpp_prvn_nm")
    want_te.append(mt); want_tec.append(ct)
check("syn car expanding mean", exp["mean"].values, want_mean)
# no history yet -> pipeline cnt is NaN (apply_features fills it to 0 later)
check("syn car expanding cnt", exp["cnt"].fillna(0).values, want_cnt)
check("syn car trailing-7d mean", tr7["mean"].values, want_tr7)
check("syn car trailing-7d cnt", tr7["cnt"].fillna(0).values, want_tr7c)
check("syn stage goods_send mean", st["st_goods_send_mean"].values, want_st)
check("syn te_state log_mean", te["log_mean"].values, want_te)
check("syn te_state cnt", te["cnt"].fillna(0).values, want_tec)

# ---------------------------------------------------------------- 2. real sample
print("== 2. real sample (200 random rows) ==")
train = M.load_train("train_sample.csv")
train = M.add_time_features(train)
train = M.add_stage_durations(train)
fit = train[train["pay_date"] <= "2026-09-10"].copy()
fit["sign_date"] = (fit["pay_time"] + pd.to_timedelta(fit["y_total_hours"].astype(float), unit="h")).dt.normalize()
lk2 = M.build_lookups(fit, history_mode="knowable")
rng = np.random.RandomState(7)
idx = rng.choice(fit.index.values, size=150, replace=False)
val = train[(train["pay_date"] >= "2026-09-11") & (train["pay_date"] <= "2026-09-13")]
idx2 = rng.choice(val.index.values, size=50, replace=False)
tgt2 = pd.concat([fit.loc[idx], val.loc[idx2]])
X, _, _ = M.apply_features(lk2, tgt2)
tgt2 = M.add_time_features(tgt2)
want_mean, want_cnt, want_tr7, want_st, want_te = [], [], [], [], []
for _, r in tgt2.iterrows():
    m, c = brute_car(fit, r)
    want_mean.append(m); want_cnt.append(c)
    m7, _ = brute_car(fit, r, window=7)
    want_tr7.append(m7)
    ms, _ = brute_stage(fit, r, "goods_send_time", "dur_goods_send")
    want_st.append(ms)
    mt, _ = brute_te(fit, r, "shpp_prvn_nm")
    want_te.append(mt)
check("real car expanding mean", X["car_y_mean"].values, want_mean)
check("real car expanding cnt", X["car_cnt"].values, want_cnt)
check("real car trailing-7d mean", X["car_y_mean_7d"].values, want_tr7)
check("real stage goods_send mean", X["st_goods_send_mean"].values, want_st)
# TE raw lookup (smoothed feats value is derived from this)
te2 = lk2["te_state"].expanding(tgt2)
check("real te_state log_mean", te2["log_mean"].values, want_te)

# ---------------------------------------------------------------- 3. leakage property
print("== 3. leakage property ==")
bad = 0
for _, r in tgt2.iterrows():
    D = r["decision_date"]
    known = fit[(fit["lgs_company_nm"] == r["lgs_company_nm"]) &
                (fit["sign_date"] <= D - pd.Timedelta(days=1))]
    if len(known) != int(X.loc[r.name, "car_cnt"]):
        bad += 1
print(f"  car_cnt == #labels with sign_date <= decision_date-1: "
      f"{len(tgt2) - bad}/{len(tgt2)} rows" if bad == 0 else f"  FAIL: {bad} rows off")
if bad:
    FAIL.append(f"leakage property: {bad} rows")

# ---------------------------------------------------------------- 4. legacy mode smoke
print("== 4. legacy paydate mode smoke ==")
lk_old = M.build_lookups(fit, before="2026-09-11", history_mode="paydate")
X_old, _, _ = M.apply_features(lk_old, tgt2)
print(f"  built ok, car_y_mean sample: {X_old['car_y_mean'].iloc[:3].tolist()}")

# ---------------------------------------------------------------- 5. pandas-3 regression
# Ray's Mac runs pandas 3, whose pd.to_datetime parses ISO strings to
# datetime64[us], while to_timedelta defaults to ns: the two history date
# keys ended up in different resolutions and merge_asof raised
# "incompatible merge keys [1] dtype('<M8[us]') and dtype('<M8[ns]')".
# Simulate that here by forcing all input timestamps to us, then verify the
# lookups still return the same (brute-force) values.
print("== 5. pandas-3 regression (us-resolution inputs) ==")
train_us = train.copy()
for c in ["pay_time", "issue_time", "goods_send_time", "takeoff_time",
          "customs_clear_time", "accept_time"]:
    if c in train_us.columns:
        train_us[c] = pd.to_datetime(train_us[c]).astype("datetime64[us]")
train_us = M.add_time_features(train_us)
train_us = M.add_stage_durations(train_us)
fit_us = train_us[train_us["pay_date"] <= "2026-09-10"].copy()
lk_us = M.build_lookups(fit_us, history_mode="knowable")
tgt2_us = train_us.loc[tgt2.index]  # same rows, us-resolution inputs
X_us, _, _ = M.apply_features(lk_us, tgt2_us)
check("us-input car expanding mean", X_us["car_y_mean"].values, want_mean)
check("us-input car expanding cnt", X_us["car_cnt"].values, want_cnt)
check("us-input stage goods_send mean", X_us["st_goods_send_mean"].values, want_st)

print()
if FAIL:
    print("FAILURES:")
    for f in FAIL:
        print(" -", f)
    raise SystemExit(1)
print("ALL CHECKS PASSED")
