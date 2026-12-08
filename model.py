"""F4 modelling pipeline — sample experiments + shared functions for run_full.py.

Rules enforced here (see task brief + official docs):
  * KNOWABLE-DAY HISTORY (2026-12-08 refactor). A label is knowable only
    once its parcel has signed: sign_time = pay_time + y_total_hours
    (verified: y = sign_time - pay_time on all 105,655 sample rows, max
    error 0.0h). History tables are keyed by the KNOWABLE day
    (sign_date = sign_time.normalize()), and a row's features use only
    labels with sign_date <= decision_date - 1, where decision_date =
    issue_time.normalize() (the decision moment). Same-day signings are
    excluded. This one rule covers train / validation / test with identical
    semantics, so no split-date `before` filter is needed anywhere.
  * The 43 stage timestamps are NEVER per-parcel features. They enter only
    as historical aggregates keyed by each stage's own completion day, and a
    stage duration enters history only once that stage has happened
    (stage date <= decision_date - 1).
  * Model selection uses ONLY the official F4 score (A primary, B secondary).
  * Calibration is searched on Sep 11-12 and scored honestly on Sep 13
    (never the same rows), with shrinkage scored inside the objective.
  * Validation is time-based walk-forward; encodings/history are computed
    inside each fold from pre-fold data only.
  * Tail-censoring probe (probe_labels.py, 2026-12-08): late-pay tails are
    NOT systematically shorter at the quantiles used (tau <= 0.97); the
    missing mass is ~0.07% of the extreme tail (>1000h). drop-tail-days
    stays 0; the knowable-day rule already keeps not-yet-signed labels out
    of history.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constants
DECISION_COLS = [
    "pkg_no", "pkg_goods_cnt", "weight", "shpp_country_nm", "shpp_prvn_nm",
    "shpp_city_nm", "stk_cate_tp_nm", "shpp_chnl", "lgs_company_nm",
    "combine_flag", "combine_type", "start_airport_cd", "end_airport_cd",
    "mode_category", "pay_mthd", "business_tp", "operation_type", "route_cat",
    "sale_area", "send_country_nm", "shpp_post_no", "pay_time", "issue_time",
]
CAT_COLS = [
    "lgs_company_nm", "shpp_prvn_nm", "stk_cate_tp_nm", "shpp_chnl",
    "combine_flag", "combine_type", "start_airport_cd", "end_airport_cd",
    "mode_category", "business_tp", "operation_type", "route_cat", "sale_area",
]
# stage durations (from issue_time), used ONLY for historical aggregates
STAGE_DURS = {
    "goods_send": "goods_send_time",   # warehouse out
    "takeoff": "takeoff_time",         # linehaul
    "customs": "customs_clear_time",   # clearance
    "accept": "accept_time",           # last-mile pickup
}
LABEL = "y_total_hours"
CARRIERS = ["LSP_0001", "LSP_0002", "LSP_0003", "LSP_0004",
            "LSP_0005", "LSP_0006", "LSP_0007", "LSP_0008"]

# ---------------------------------------------------------------- scoring
# verbatim copy of the official score() from ~/workspace/user/files/score.py
def score_f4(g, y, T):
    d = pd.DataFrame({"g": np.asarray(g), "y": np.asarray(y, float),
                      "T": np.asarray(T, float)})
    me = abs(d["T"].mean() - d["y"].mean())
    r = (d["y"] <= d["T"]).groupby(d["g"]).mean()
    s = ((d["y"] - d["T"]) > 24).groupby(d["g"]).mean()
    pen_on = 5 * np.maximum(0, (0.90 - r) * 100).sum()
    pen_sev = 5 * np.maximum(0, (s - 0.03) * 100).sum()
    return dict(ME=float(me), pen_ontime=float(pen_on),
                pen_severe=float(pen_sev), B=float(me + pen_on),
                A=float(me + pen_on + pen_sev))


def per_carrier_table(g, y, T):
    d = pd.DataFrame({"g": np.asarray(g), "y": np.asarray(y, float),
                      "T": np.asarray(T, float)})
    out = {}
    for gg, sub in d.groupby("g"):
        out[str(gg)] = dict(
            n=int(len(sub)),
            mean_y=round(float(sub["y"].mean()), 1),
            mean_T=round(float(sub["T"].mean()), 1),
            ontime=round(float((sub["y"] <= sub["T"]).mean()), 3),
            severe=round(float(((sub["y"] - sub["T"]) > 24).mean()), 3),
        )
    return out

# ---------------------------------------------------------------- loading
def load_train(path, usecols=None):
    df = pd.read_csv(path, usecols=usecols)
    df["pay_time"] = pd.to_datetime(df["pay_time"])
    df["issue_time"] = pd.to_datetime(df["issue_time"])
    return df


def load_test(path):
    df = pd.read_csv(path)
    df["pay_time"] = pd.to_datetime(df["pay_time"])
    df["issue_time"] = pd.to_datetime(df["issue_time"])
    return df


def add_time_features(df):
    df = df.copy()
    # FIX (2026-12-08): force ALL date keys to datetime64[ns]. pandas 3
    # parses ISO strings to datetime64[us] while to_timedelta defaults to
    # ns, so decision_date (from issue_time) and sign_date (pay_time + y)
    # ended up in different resolutions on Ray's Mac and merge_asof raised
    # "incompatible merge keys [1] dtype('<M8[us]') and dtype('<M8[ns]')".
    # On pandas 2 everything is ns, which is why the VM never saw it.
    df["pay_date"] = df["pay_time"].dt.normalize().astype("datetime64[ns]")
    df["pay_hour"] = df["pay_time"].dt.hour.astype(float)
    df["pay_dow"] = df["pay_time"].dt.dayofweek.astype(float)
    df["days_since_start"] = (df["pay_date"] - pd.Timestamp("2026-08-01")).dt.days.astype(float)
    df["gap_h"] = (df["issue_time"] - df["pay_time"]).dt.total_seconds() / 3600.0
    df["is_air"] = df["start_airport_cd"].notna().astype(float)
    df["has_combine_type"] = df["combine_type"].notna().astype(float)
    # DECISION MOMENT (official brief): the parcel is decided at issue_time.
    # decision_date is the lookup key for knowable-day history.
    df["decision_date"] = df["issue_time"].dt.normalize().astype("datetime64[ns]")
    missing = df["decision_date"].isna()
    if missing.any():
        df.loc[missing, "decision_date"] = df.loc[missing, "pay_date"]
    return df


def add_stage_durations(df):
    """Stage durations in hours from issue_time; clipped, NaN if missing/invalid.
    Used ONLY to build historical aggregates, never as per-parcel features."""
    df = df.copy()
    for name, col in STAGE_DURS.items():
        if col in df.columns:
            t = pd.to_datetime(df[col], errors="coerce")
            dur = (t - df["issue_time"]).dt.total_seconds() / 3600.0
            dur = dur.where((dur >= -1) & (dur <= 2160))
            df[f"dur_{name}"] = dur.clip(lower=0)
    return df

# ---------------------------------------------------------------- history machinery
def _align_by_dtypes(left, right, keys):
    """merge_asof requires `by` keys to have identical dtypes, and its asof
    join only accepts int64 (not int32) integer keys. Cast both sides to a
    common, join-safe dtype: int64 for integers, otherwise the right dtype."""
    for k in keys:
        ld, rd = left[k].dtype, right[k].dtype
        if pd.api.types.is_integer_dtype(ld) or pd.api.types.is_integer_dtype(rd):
            left[k] = left[k].astype("int64")
            right[k] = right[k].astype("int64")
        elif ld != rd:
            left[k] = left[k].astype(rd)
    return left, right


class CumLookup:
    """Expanding / trailing aggregates of a value, strictly knowable before a
    parcel's decision moment, per key. Built from `fit` rows only.

    Knowable-day semantics (default): each fit row enters the cumulative
    table on its KNOWABLE day (date_col="sign_date" = sign_time.normalize()),
    and a target row looks the table up as of its decision day - 1
    (lookup_col="decision_date"). A label therefore contributes to a row's
    history iff sign_date <= decision_date - 1, i.e. it was known before the
    decision moment; same-day signings are excluded. No split-date filter is
    needed: the asof key does the work for train, validation and test alike.

    Legacy mode (date_col="pay_date", lookup_col="pay_date") reproduces the
    old pay-date-keyed tables; kept only to compare old vs new validation
    scores. Do NOT use it for the submission path.

    Internally: per (key, date) daily sums; cumulative sums over dates;
    merge_asof(backward) on lookup day - shift_days. Trailing p90/p97 are
    count-weighted averages of daily p90/p97 (approximation, valid because
    daily distributions are stable); trailing means are exact.
    """
    def __init__(self, fit, keys, value="y_total_hours", log_value="log_y",
                 with_quantiles=True, date_col="pay_date", lookup_col=None):
        self.keys = list(keys)
        self.value = value
        self.log_value = log_value
        self.date_col = date_col
        self.lookup_col = lookup_col or date_col
        gb = fit.groupby(self.keys + [self.date_col], observed=True)
        agg = {"cnt": (value, "size"), "sum_y": (value, "sum"),
               "sum_log": (log_value, "sum")}
        if with_quantiles:
            agg["p90"] = (value, lambda s: s.quantile(0.90))
            agg["p97"] = (value, lambda s: s.quantile(0.97))
        daily = gb.agg(**agg).reset_index()
        if with_quantiles:
            daily["w_p90"] = daily["cnt"] * daily["p90"]
            daily["w_p97"] = daily["cnt"] * daily["p97"]
            cum_cols = ["cnt", "sum_y", "sum_log", "w_p90", "w_p97"]
        else:
            cum_cols = ["cnt", "sum_y", "sum_log"]
        # defense: the merge key must be datetime64[ns] on both sides
        # (see add_time_features note about pandas 3 us vs ns).
        daily[self.date_col] = pd.to_datetime(daily[self.date_col]).astype("datetime64[ns]")
        daily = daily.sort_values(self.date_col)
        daily[["cum_" + c for c in cum_cols]] = (
            daily.groupby(self.keys, observed=True)[cum_cols].cumsum())
        self.daily = daily
        self.cum_cols = ["cum_" + c for c in cum_cols]
        self.with_quantiles = with_quantiles

    def _lookup(self, target, shift_days):
        """Cumulative sums of daily rows with date <= target lookup day - shift_days.

        FIX (2026-12-07, verified against brute force): merge_asof RESETS
        the index to RangeIndex, so `m.sort_index()` did not restore the
        target order — rows landed on wrong parcels (and on offset-index
        targets such as the validation slice, every value became NaN).
        Restore it explicitly: m.index = left.index, then reindex to
        target.index. NOTE: the frames must stay sorted by the merge key
        alone — sorting by (keys, key) makes merge_asof raise
        "left keys must be sorted".
        """
        left = target[[self.lookup_col] + self.keys].copy()
        left["_d"] = left[self.lookup_col] - pd.Timedelta(days=shift_days)
        # defense: merge_asof requires identical datetime resolutions;
        # force ns (pandas 3 may hand us datetime64[us] here).
        left["_d"] = pd.to_datetime(left["_d"]).astype("datetime64[ns]")
        left = left.sort_values("_d")
        right = self.daily[[self.date_col] + self.keys + self.cum_cols].sort_values(self.date_col)
        left = _align_by_dtypes(left, right, self.keys)[0]
        m = pd.merge_asof(left, right, left_on="_d", right_on=self.date_col,
                          by=self.keys, direction="backward", suffixes=("", "_r"))
        m.index = left.index
        m = m.reindex(target.index)
        return m[self.cum_cols]

    def expanding(self, target):
        c = self._lookup(target, 1)
        out = pd.DataFrame(index=target.index)
        cnt = c["cum_cnt"].astype(float)
        out["cnt"] = cnt
        out["mean"] = c["cum_sum_y"] / cnt
        out["log_mean"] = c["cum_sum_log"] / cnt
        if self.with_quantiles:
            out["p90"] = c["cum_w_p90"] / cnt
            out["p97"] = c["cum_w_p97"] / cnt
        return out

    def trailing(self, target, window):
        c1 = self._lookup(target, 1)
        # FIX (2026-12-08): c0 is NaN when the key has no history before the
        # window start; the true cumulative sum there is 0, not missing.
        # Without this the whole trailing feature was NaN for early rows
        # (28d window: 74% NaN on the sample fit set, truth 3%).
        c0 = self._lookup(target, window + 1).fillna(0)
        cnt = (c1["cum_cnt"] - c0["cum_cnt"]).astype(float)
        out = pd.DataFrame(index=target.index)
        out["cnt"] = cnt
        out["mean"] = (c1["cum_sum_y"] - c0["cum_sum_y"]) / cnt
        if self.with_quantiles:
            out["p90"] = (c1["cum_w_p90"] - c0["cum_w_p90"]) / cnt
            out["p97"] = (c1["cum_w_p97"] - c0["cum_w_p97"]) / cnt
        return out


class StageLookup:
    """Expanding per-carrier stage-duration aggregates (mean/p90 per stage).

    Knowable-day semantics (default): each stage duration enters history on
    the day that stage completed (its own timestamp normalized), and a target
    row looks it up as of its decision day - 1. A stage duration therefore
    contributes iff that stage had happened before the decision moment.
    Legacy mode groups by pay_date (and honours `before`); kept only for the
    old-vs-new comparison.
    """
    def __init__(self, fit, keys=("lgs_company_nm",), before=None,
                 history_mode="knowable"):
        self.keys = list(keys)
        self.history_mode = history_mode
        self.lookup_col = "decision_date" if history_mode == "knowable" else "pay_date"
        self.lookups = {}
        for name in STAGE_DURS:
            col = f"dur_{name}"
            sub = fit.dropna(subset=[col])
            if history_mode == "knowable":
                tcol = STAGE_DURS[name]
                if tcol not in fit.columns:
                    continue
                sub = sub.copy()
                sub["_sdate"] = pd.to_datetime(sub[tcol]).dt.normalize().astype("datetime64[ns]")
                date_col = "_sdate"
            else:
                if before is not None:
                    # a stage duration is knowable only once that stage happened
                    tcol = STAGE_DURS[name]
                    if tcol in fit.columns:
                        # stage columns may still be strings (model.py's
                        # load_train does not parse them); parse before comparing.
                        sub = sub[pd.to_datetime(sub[tcol]) < pd.Timestamp(before)]
                date_col = "pay_date"
            if len(sub) == 0:
                continue
            daily = sub.groupby(self.keys + [date_col], observed=True).agg(
                cnt=(col, "size"),
                sum_d=(col, "sum"),
                p90=(col, lambda s: s.quantile(0.90)),
            ).reset_index()
            daily["w_p90"] = daily["cnt"] * daily["p90"]
            # defense: the merge key must be datetime64[ns] on both sides
            # (see add_time_features note about pandas 3 us vs ns).
            daily[date_col] = pd.to_datetime(daily[date_col]).astype("datetime64[ns]")
            daily = daily.sort_values(date_col)
            daily[["cum_cnt", "cum_sum_d", "cum_w_p90"]] = (
                daily.groupby(self.keys, observed=True)[["cnt", "sum_d", "w_p90"]].cumsum())
            self.lookups[name] = (daily, date_col)

    def expanding(self, target):
        out = pd.DataFrame(index=target.index)
        for name, (daily, date_col) in self.lookups.items():
            left = target[[self.lookup_col] + self.keys].copy()
            left["_d"] = left[self.lookup_col] - pd.Timedelta(days=1)
            # defense: merge_asof requires identical datetime resolutions;
            # force ns (pandas 3 may hand us datetime64[us] here).
            left["_d"] = pd.to_datetime(left["_d"]).astype("datetime64[ns]")
            # FIX (2026-12-07): same merge_asof index bug as CumLookup —
            # restore the target index explicitly (frames stay sorted by
            # the merge key alone; sorting by (keys, key) is rejected).
            left = left.sort_values("_d")
            right = daily[[date_col] + self.keys +
                          ["cum_cnt", "cum_sum_d", "cum_w_p90"]].sort_values(date_col)
            left = _align_by_dtypes(left, right, self.keys)[0]
            m = pd.merge_asof(left, right, left_on="_d", right_on=date_col,
                              by=self.keys, direction="backward")
            m.index = left.index
            m = m.reindex(target.index)
            cnt = m["cum_cnt"].astype(float)
            out[f"st_{name}_mean"] = m["cum_sum_d"] / cnt
            out[f"st_{name}_p90"] = m["cum_w_p90"] / cnt
        return out

# ---------------------------------------------------------------- feature builder
NUM_FEATURES = None  # filled by build_features


HIST_LEVELS = [
    ("car", ["lgs_company_nm"]),
    ("cs", ["lgs_company_nm", "shpp_prvn_nm"]),
    ("cw", ["lgs_company_nm", "stk_cate_tp_nm"]),
    ("wc", ["stk_cate_tp_nm", "shpp_chnl"]),
    ("gl", ["_g"]),
]


def build_lookups(fit_df, before=None, history_mode="knowable"):
    """Build all history/target-encoding lookup tables from `fit_df` once.
    fit_df must have the label and the dur_* stage columns (see
    add_stage_durations). Returns a dict of lookup objects; reuse it for
    several target sets instead of rebuilding (expensive on 5M rows).

    history_mode="knowable" (default, submission path): tables are keyed by
    the day each label/stage became known (sign_date for labels, each
    stage's own completion day for durations). A target row sees only what
    was known before its decision moment (decision_date - 1). No `before`
    filter is applied or needed — the asof key enforces it for train,
    validation and test alike. Test prediction uses ALL training data
    (explicitly permitted by the brief); only the *features* are as-of.

    history_mode="paydate" (legacy, comparison only): the old pay-date-keyed
    tables; `before` filters training-side labels to sign_time < before
    (validation folds only, per the official brief). Do NOT use for the
    submission path."""
    fit = fit_df.copy()
    fit["log_y"] = np.log(fit[LABEL].clip(lower=1.0))
    fit["_g"] = "ALL"
    if history_mode == "knowable":
        sign_time = fit["pay_time"] + pd.to_timedelta(fit[LABEL].astype(float), unit="h")
        # force ns: on pandas 3 the sum above can come out ns while
        # decision_date (parsed from strings) is us -> merge_asof MergeError.
        fit["sign_date"] = sign_time.dt.normalize().astype("datetime64[ns]")
        fit_y = fit
        date_col, lookup_col = "sign_date", "decision_date"
    else:
        if before is not None:
            before = pd.Timestamp(before)
            sign_time = fit["pay_time"] + pd.to_timedelta(fit[LABEL].astype(float), unit="h")
            fit_y = fit[sign_time < before].copy()
        else:
            fit_y = fit
        date_col, lookup_col = "pay_date", "pay_date"
    lk = {}
    for tag, keys in HIST_LEVELS:
        lk[tag] = CumLookup(fit_y, keys, with_quantiles=(tag in ("car", "gl")),
                            date_col=date_col, lookup_col=lookup_col)
    lk["stage"] = StageLookup(fit, before=before, history_mode=history_mode)
    lk["te_state"] = CumLookup(fit_y, ["shpp_prvn_nm"], with_quantiles=False,
                               date_col=date_col, lookup_col=lookup_col)
    lk["te_city"] = CumLookup(fit_y, ["shpp_city_nm"], with_quantiles=False,
                              date_col=date_col, lookup_col=lookup_col)
    lk["te_pc"] = CumLookup(fit_y, ["shpp_post_no"], with_quantiles=False,
                            date_col=date_col, lookup_col=lookup_col)
    return lk


def apply_features(lookups, target_df):
    """Build the feature matrix for `target_df` from prebuilt `lookups`."""
    tgt = add_time_features(target_df)
    tgt_g = tgt.copy()
    tgt_g["_g"] = "ALL"

    feats = pd.DataFrame(index=tgt.index)
    feats["pkg_goods_cnt"] = tgt["pkg_goods_cnt"].astype(float)
    feats["weight"] = tgt["weight"].astype(float)
    feats["pay_hour"] = tgt["pay_hour"]
    feats["pay_dow"] = tgt["pay_dow"]
    feats["days_since_start"] = tgt["days_since_start"]
    feats["gap_h"] = tgt["gap_h"].clip(0, 72)
    feats["is_air"] = tgt["is_air"]
    feats["has_combine_type"] = tgt["has_combine_type"]

    # --- expanding history aggregates at several key levels
    for tag, keys in HIST_LEVELS:
        use_tgt = tgt_g if tag == "gl" else tgt
        e = lookups[tag].expanding(use_tgt)
        feats[f"{tag}_y_mean"] = e["mean"]
        feats[f"{tag}_log_mean"] = e["log_mean"]
        feats[f"{tag}_cnt"] = e["cnt"]
        if tag in ("car", "gl"):
            feats[f"{tag}_y_p90"] = e["p90"]
            feats[f"{tag}_y_p97"] = e["p97"]
    # --- trailing 7/28d at carrier + global level (recent trend)
    for tag in ("car", "gl"):
        use_tgt = tgt_g if tag == "gl" else tgt
        for w in (7, 28):
            t = lookups[tag].trailing(use_tgt, w)
            feats[f"{tag}_y_mean_{w}d"] = t["mean"]
            feats[f"{tag}_y_p90_{w}d"] = t["p90"]
    # --- stage-duration history (carrier level, expanding)
    st = lookups["stage"].expanding(tgt)
    for c in st.columns:
        feats[c] = st[c]
    # --- target encoding (expanding log-y mean, hierarchical smoothing)
    # state <- global ; city <- state ; postcode <- city
    gl_log = feats["gl_log_mean"]
    st_e = lookups["te_state"].expanding(tgt)
    te_state = (st_e["cnt"] * st_e["log_mean"] + 50 * gl_log) / (st_e["cnt"] + 50)
    te_state = te_state.fillna(gl_log)
    feats["te_state_log"] = te_state
    feats["te_state_cnt"] = st_e["cnt"]
    ct_e = lookups["te_city"].expanding(tgt)
    te_city = (ct_e["cnt"] * ct_e["log_mean"] + 30 * te_state) / (ct_e["cnt"] + 30)
    feats["te_city_log"] = te_city.fillna(te_state)
    feats["te_city_cnt"] = ct_e["cnt"]
    pc_e = lookups["te_pc"].expanding(tgt)
    te_pc = (pc_e["cnt"] * pc_e["log_mean"] + 20 * feats["te_city_log"]) / (pc_e["cnt"] + 20)
    feats["te_pc_log"] = te_pc.fillna(feats["te_city_log"])
    feats["te_pc_cnt"] = pc_e["cnt"]

    # fill remaining NaN (no history yet, e.g. first days). Counts mean "no
    # history" so they become 0; other columns keep NaN (both engines handle
    # missing natively). FIX (2026-12-07): filling counts with the global
    # mean delivery time (~170h) was wrong and misleading.
    for c in feats.columns:
        if c.endswith("_cnt") and feats[c].isna().any():
            feats[c] = feats[c].fillna(0.0)
    # memory (2026-12-08): float32 halves the feature matrix on 5.27M rows;
    # both engines accept it and the precision loss is negligible here.
    num_cols = [c for c in feats.columns if c not in CAT_COLS]
    feats[num_cols] = feats[num_cols].astype("float32")
    # categoricals (native LightGBM / CatBoost handling)
    for c in CAT_COLS:
        feats[c] = tgt[c].astype("category")
    return feats, num_cols, CAT_COLS


def build_features(fit_df, target_df, before=None, history_mode="knowable"):
    """Build the full feature matrix for `target_df` using history from `fit_df`
    only. Returns (X, num_cols, cat_cols). fit_df must have label + stage
    columns; target_df needs only the 23 decision columns. history_mode is
    passed through to build_lookups (knowable = submission path; paydate =
    legacy comparison only)."""
    return apply_features(build_lookups(fit_df, before=before, history_mode=history_mode),
                          target_df)


# ---------------------------------------------------------------- models
def lgbm_quantile(Xtr, ytr_log, tau, n_est=800, seed=42, num_threads=4,
                  num_leaves=63, min_data_in_leaf=100, learning_rate=0.05):
    import lightgbm as lgb
    params = dict(objective="quantile", alpha=tau, learning_rate=learning_rate,
                  num_leaves=num_leaves, min_data_in_leaf=min_data_in_leaf,
                  feature_fraction=0.9,
                  bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0,
                  n_estimators=n_est, random_state=seed, n_jobs=num_threads,
                  verbose=-1)
    m = lgb.LGBMRegressor(**params)
    m.fit(Xtr, ytr_log, categorical_feature=[c for c in CAT_COLS if c in Xtr.columns])
    return m


def lgbm_mean(Xtr, ytr_log, n_est=800, seed=42, num_threads=4):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="regression", learning_rate=0.05,
                          num_leaves=63, min_data_in_leaf=100,
                          feature_fraction=0.9, bagging_fraction=0.9,
                          bagging_freq=1, lambda_l2=1.0, n_estimators=n_est,
                          random_state=seed, n_jobs=num_threads, verbose=-1)
    m.fit(Xtr, ytr_log, categorical_feature=[c for c in CAT_COLS if c in Xtr.columns])
    return m


def catboost_quantile(Xtr, ytr_log, tau, n_est=800, seed=42):
    from catboost import CatBoostRegressor, Pool
    # CatBoost rejects NaN in categorical features: stringify + explicit level
    X = Xtr.copy()
    for c in CAT_COLS:
        if c in X.columns:
            X[c] = X[c].astype(str).replace("nan", "MISSING").fillna("MISSING")
    cat_idx = [X.columns.get_loc(c) for c in CAT_COLS if c in X.columns]
    m = CatBoostRegressor(loss_function=f"Quantile:alpha={tau}", iterations=n_est,
                          learning_rate=0.05, depth=8, random_seed=seed,
                          verbose=False, allow_writing_files=False)
    m.fit(Pool(X, ytr_log, cat_features=cat_idx))
    # store the stringified column handling on the model for predict()
    m._f4_cat_cols = [c for c in CAT_COLS if c in Xtr.columns]
    return m


def catboost_predict(model, X):
    X = X.copy()
    for c in getattr(model, "_f4_cat_cols", []):
        if c in X.columns:
            X[c] = X[c].astype(str).replace("nan", "MISSING").fillna("MISSING")
    return model.predict(X)


def _hgb_encode(Xtr, enc, cat_cols, fit):
    """Ordinal-encode the categorical columns into NEW float columns.

    NOTE (pandas 3 fix): never assign encoded numbers back into the original
    string columns — pandas 3 stores them as strict `str` dtype and the
    assignment raises TypeError. Drop the string columns and append the
    encoded values as float columns instead. Fit and predict use this same
    helper, so column order stays identical.
    """
    X = Xtr.copy()
    for c in CAT_COLS:
        if c in X.columns:
            X[c] = X[c].astype(str)
    if not cat_cols:
        return X
    if fit:
        encoded = enc.fit_transform(X[cat_cols])
    else:
        encoded = enc.transform(X[cat_cols])
    X = X.drop(columns=cat_cols)
    enc_df = pd.DataFrame(np.asarray(encoded, dtype=float),
                          columns=[f"enc_{c}" for c in cat_cols],
                          index=X.index)
    return pd.concat([X, enc_df], axis=1)


def hgb_quantile(Xtr, ytr_log, tau, seed=42):
    """sklearn HistGradientBoosting fallback (used when LightGBM is missing)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.preprocessing import OrdinalEncoder
    cat_cols = [c for c in CAT_COLS if c in Xtr.columns]
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X = _hgb_encode(Xtr, enc, cat_cols, fit=True)
    m = HistGradientBoostingRegressor(loss="quantile", quantile=tau,
                                      learning_rate=0.06, max_iter=500,
                                      max_leaf_nodes=63, min_samples_leaf=100,
                                      l2_regularization=1.0, random_state=seed)
    m.fit(X, ytr_log)
    return (m, enc, cat_cols)


def _hgb_predict(model_tuple, X):
    m, enc, cat_cols = model_tuple
    X = _hgb_encode(X, enc, cat_cols, fit=False)
    return m.predict(X)


# ---------------------------------------------------------------- calibration
def _total_A(pred, y, g):
    return score_f4(g, y, pred)["A"]


def calibrate_delta(pred_base, y, g, grid=None, shrink_m=300.0, passes=2):
    """Per-carrier additive shift on top of base predictions, chosen by exact
    score A via coordinate descent. Shrinkage is part of the objective, not a
    post-hoc patch: for every candidate unshrunk delta the count-weighted
    global delta is recomputed and the candidate is shrunk toward it BEFORE
    scoring, so the search optimises the effective (shrunk) delta directly.
    Score A already prices 90%/3% violations, so no separate constraint
    patch is needed. Grid defaults to [-40, 120] step 2. Returns
    (pred_cal, effective_delta_dict, global_delta)."""
    if grid is None:
        grid = list(range(-40, 121, 2))
    pred = np.asarray(pred_base, dtype=float)
    y = np.asarray(y, dtype=float)
    g = np.asarray(g)
    carriers = sorted(set(g))
    n_g = {c: int((g == c).sum()) for c in carriers}
    tot_n = sum(n_g.values())
    idx_map = {c: np.where(g == c)[0] for c in carriers}

    def effective(delta):
        gdelta = sum(n_g[c] * delta[c] for c in carriers) / max(tot_n, 1)
        eff = {c: (n_g[c] * delta[c] + shrink_m * gdelta) / (n_g[c] + shrink_m)
               for c in carriers}
        return eff, gdelta

    def apply_eff(eff):
        out = pred.copy()
        for c in carriers:
            out[idx_map[c]] += eff[c]
        return out

    delta = {c: 0.0 for c in carriers}
    for _ in range(passes):
        for c in carriers:
            best_d, best_A = delta[c], np.inf
            for d in grid:
                trial = dict(delta)
                trial[c] = float(d)
                eff, _ = effective(trial)
                A = _total_A(apply_eff(eff), y, g)
                if A < best_A:
                    best_A, best_d = A, float(d)
            delta[c] = best_d
    eff, gdelta = effective(delta)
    return apply_eff(eff), eff, gdelta


def calibrate_tau_choice(qpreds, y, g, taus, passes=2):
    """Per-carrier choice among trained quantile levels, by exact score A.
    qpreds: dict tau -> predictions (hours). Returns (pred, tau_dict)."""
    y = np.asarray(y, dtype=float)
    g = np.asarray(g)
    carriers = sorted(set(g))
    choice = {c: 0.90 for c in carriers}
    for _ in range(passes):
        for c in carriers:
            idx = g == c
            best_t, best_A = choice[c], np.inf
            for t in taus:
                full = np.empty(len(y))
                for c2 in carriers:
                    full[g == c2] = qpreds[choice[c2] if c2 != c else t][g == c2]
                A = _total_A(full, y, g)
                if A < best_A:
                    best_A, best_t = A, t
            choice[c] = best_t
    full = np.empty(len(y))
    for c in carriers:
        full[g == c] = qpreds[choice[c]][g == c]
    return full, choice


# ---------------------------------------------------------------- fold runner
def run_fold(train, fit_cutoff, val_start, val_end, config):
    """One walk-forward fold. Returns dict with scores + predictions."""
    t0 = time.time()
    fit_cutoff = pd.Timestamp(fit_cutoff)
    val_start = pd.Timestamp(val_start)
    val_end = pd.Timestamp(val_end)
    fit = train[train["pay_date"] <= fit_cutoff].copy()
    val = train[(train["pay_date"] >= val_start) & (train["pay_date"] <= val_end)].copy()
    if config.get("drop_tail_days"):
        cut = fit_cutoff - pd.Timedelta(days=config["drop_tail_days"])
        fit_q = fit[fit["pay_date"] <= cut].copy()
    else:
        fit_q = fit
    Xfit, num_cols, _ = build_features(
        fit, fit, before=(val_start if config.get("history_mode", "knowable") == "paydate" else None),
        history_mode=config.get("history_mode", "knowable"))
    Xval, _, _ = build_features(
        fit, val, before=(val_start if config.get("history_mode", "knowable") == "paydate" else None),
        history_mode=config.get("history_mode", "knowable"))
    yfit = fit[LABEL].values.astype(float)
    yfit_q = fit_q[LABEL].values.astype(float)
    # feature rows for the quantile fit must match fit_q rows
    Xfit_q = Xfit.loc[fit_q.index] if config.get("drop_tail_days") else Xfit
    yval = val[LABEL].values.astype(float)
    gval = val["lgs_company_nm"].values
    taus = config.get("taus", [0.85, 0.90, 0.93, 0.97])
    n_est = config.get("n_est", 800)
    lgb_kw = dict(num_leaves=config.get("num_leaves", 63),
                  min_data_in_leaf=config.get("min_data_in_leaf", 100),
                  learning_rate=config.get("learning_rate", 0.05))
    preds = {}
    models = {}
    for tau in taus:
        m = lgbm_quantile(Xfit_q, np.log(np.clip(yfit_q, 1, None)), tau,
                          n_est=n_est, seed=42, **lgb_kw)
        models[tau] = m
        preds[tau] = np.exp(m.predict(Xval))
    mean_m = lgbm_mean(Xfit, np.log(np.clip(yfit, 1, None)), n_est=n_est, seed=42)
    resid = np.log(np.clip(yfit, 1, None)) - mean_m.predict(Xfit)
    smear = float(np.mean(np.exp(resid)))
    mean_pred_val = np.exp(mean_m.predict(Xval)) * smear
    preds["mean"] = mean_pred_val
    out = {"fit_n": int(len(fit)), "fit_q_n": int(len(fit_q)), "val_n": int(len(val)),
           "seconds": round(time.time() - t0, 1)}
    out["scores"] = {}
    out["scores"]["mean_model"] = score_f4(gval, yval, preds["mean"])
    for tau in taus:
        out["scores"][f"q{tau}_raw"] = score_f4(gval, yval, preds[tau])
    # --- headline calibration: search on val[:-1 day], honest on last day
    # (never tune and score on the same rows). Reference = whole val window.
    s_mask = (val["pay_date"] < val_end).values
    h_mask = (val["pay_date"] == val_end).values
    q_s = {t: p[s_mask] for t, p in preds.items() if t != "mean"}
    y_s, g_s = yval[s_mask], gval[s_mask]
    tau_pred_s, tau_choice = calibrate_tau_choice(q_s, y_s, g_s, taus)
    out["scores"]["q_tau_choice_search"] = score_f4(g_s, y_s, tau_pred_s)
    cal_s, delta, gdelta = calibrate_delta(tau_pred_s, y_s, g_s)
    out["scores"]["q_tau_choice_cal_delta_search"] = score_f4(g_s, y_s, cal_s)
    out["delta"] = {k: round(v, 1) for k, v in delta.items()}
    out["global_delta"] = round(gdelta, 1)
    out["tau_choice"] = {k: float(v) for k, v in tau_choice.items()}

    def _apply_cal(mask):
        """Apply the searched tau choice + delta to an arbitrary val subset."""
        qm = {t: p[mask] for t, p in preds.items() if t != "mean"}
        gg = gval[mask]
        full = np.empty(int(mask.sum()))
        for c in sorted(set(gg)):
            full[gg == c] = qm[tau_choice.get(c, 0.90)][gg == c]
        return full + np.array([delta.get(c, gdelta) for c in gg])

    cal_h = _apply_cal(h_mask)
    out["scores"]["q_tau_choice_cal_delta_honest"] = score_f4(
        gval[h_mask], yval[h_mask], cal_h)
    out["per_carrier_cal"] = per_carrier_table(gval[h_mask], yval[h_mask], cal_h)
    cal_r = _apply_cal(np.ones(len(val), dtype=bool))
    out["scores"]["q_tau_choice_cal_delta_ref"] = score_f4(gval, yval, cal_r)
    out["per_carrier_ref"] = per_carrier_table(gval, yval, cal_r)
    # calibration variants on q90 (full val window, diagnostics only)
    cal, _, _ = calibrate_delta(preds[0.90], yval, gval)
    out["scores"]["q90_cal_delta"] = score_f4(gval, yval, cal)
    # global-delta only (for the ablation)
    gpred = preds[0.90] + gdelta
    out["scores"]["q90_cal_global_delta"] = score_f4(gval, yval, gpred)
    # tau choice (full val, diagnostic)
    tau_pred, _ = calibrate_tau_choice(preds, yval, gval, taus)
    out["scores"]["q_tau_choice"] = score_f4(gval, yval, tau_pred)
    # spread term: q90 + delta + k*(q97-q90)
    spread = preds[0.97] - preds[0.90]
    best = None
    for k in (0.0, 0.25, 0.5, 0.75, 1.0):
        base = preds[0.90] + k * spread
        cal_k, _, _ = calibrate_delta(base, yval, gval)
        s = score_f4(gval, yval, cal_k)
        if best is None or s["A"] < best[1]["A"]:
            best = (k, s, cal_k)
    out["scores"]["q90_cal_delta_spread"] = best[1]
    out["spread_k"] = best[0]
    out["per_carrier_spread"] = per_carrier_table(gval, yval, best[2])
    # delta on higher-quantile bases
    for base_tau in (0.93, 0.97):
        cal_b, _, _ = calibrate_delta(preds[base_tau], yval, gval)
        out["scores"][f"q{base_tau}_cal_delta"] = score_f4(gval, yval, cal_b)
    out["val_pred_q90_cal"] = cal.tolist()
    return out


def flat_baseline(train, fit_cutoff, val_start, val_end, quantile=0.92):
    fit = train[train["pay_date"] <= fit_cutoff]
    val = train[(train["pay_date"] >= val_start) & (train["pay_date"] <= val_end)]
    q = fit.groupby("lgs_company_nm")[LABEL].quantile(quantile)
    pred = val["lgs_company_nm"].map(q).values.astype(float)
    return score_f4(val["lgs_company_nm"].values, val[LABEL].values, pred)

# ---------------------------------------------------------------- experiments
FOLDS = [
    ("A", "2026-08-31", "2026-09-01", "2026-09-09"),
    ("B", "2026-09-07", "2026-09-08", "2026-09-14"),
    ("C", "2026-09-10", "2026-09-11", "2026-09-13"),
]


def sensitivity_censoring(train, fit_cutoff="2026-09-10"):
    """Per-carrier q90/q97 of y with vs without the last 7/14 days of fit data."""
    fit_cutoff = pd.Timestamp(fit_cutoff)
    fit = train[train["pay_date"] <= fit_cutoff]
    rows = {}
    for drop in (0, 7, 14):
        sub = fit if drop == 0 else fit[fit["pay_date"] <= fit_cutoff - pd.Timedelta(days=drop)]
        q = sub.groupby("lgs_company_nm")[LABEL].agg(
            q90=lambda s: s.quantile(0.90), q97=lambda s: s.quantile(0.97),
            mean="mean", n="size")
        rows[drop] = q
    out = {}
    for c in CARRIERS:
        if c not in rows[0].index:
            continue
        out[c] = {
            "n_full": int(rows[0].loc[c, "n"]),
            "q90_full": round(float(rows[0].loc[c, "q90"]), 1),
            "q90_drop7": round(float(rows[7].loc[c, "q90"]), 1) if c in rows[7].index else None,
            "q90_drop14": round(float(rows[14].loc[c, "q90"]), 1) if c in rows[14].index else None,
            "q97_full": round(float(rows[0].loc[c, "q97"]), 1),
            "q97_drop7": round(float(rows[7].loc[c, "q97"]), 1) if c in rows[7].index else None,
            "q97_drop14": round(float(rows[14].loc[c, "q97"]), 1) if c in rows[14].index else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train_sample.csv")
    ap.add_argument("--n-est", type=int, default=800)
    ap.add_argument("--quick", action="store_true", help="fold C only, 300 trees")
    ap.add_argument("--out", default="experiment_results.json")
    a = ap.parse_args()
    t0 = time.time()
    print("loading", a.train, flush=True)
    train = load_train(a.train)
    train = add_time_features(train)
    train = add_stage_durations(train)
    print(f"train rows={len(train)} pay {train['pay_date'].min().date()}..{train['pay_date'].max().date()}", flush=True)

    cfg = {"n_est": 300 if a.quick else a.n_est, "taus": [0.85, 0.90, 0.93, 0.97]}
    results = {"folds": {}, "baselines": {}, "sensitivity": {}, "ablations": {}}

    # flat baselines (recompute to verify EDA numbers)
    for name, fc, vs, ve in FOLDS:
        results["baselines"][f"flat_p92_fold{name}"] = flat_baseline(train, fc, vs, ve, 0.92)
        results["baselines"][f"flat_p90_fold{name}"] = flat_baseline(train, fc, vs, ve, 0.90)
    print("baselines:", json.dumps(results["baselines"], indent=1), flush=True)

    folds = FOLDS if not a.quick else [FOLDS[2]]
    for name, fc, vs, ve in folds:
        print(f"--- fold {name}: fit<={fc} val {vs}..{ve}", flush=True)
        r = run_fold(train, fc, vs, ve, cfg)
        r.pop("val_pred_q90_cal")
        results["folds"][name] = r
        for k, v in r["scores"].items():
            print(f"  fold {name} {k:28s} A={v['A']:8.2f} B={v['B']:8.2f} "
                  f"ME={v['ME']:6.2f} pen_on={v['pen_ontime']:7.2f} pen_sev={v['pen_severe']:7.2f}", flush=True)
        print(f"  delta={r['delta']} spread_k={r['spread_k']} tau={r['tau_choice']}", flush=True)
        with open(a.out, "w") as f:  # checkpoint after each fold
            json.dump(results, f, indent=1, default=str)

    # --- censoring sensitivity
    results["sensitivity"] = sensitivity_censoring(train)
    print("sensitivity (q90/q97, full vs drop last 7/14d):", flush=True)
    for c, v in results["sensitivity"].items():
        print(f"  {c}: q90 {v['q90_full']} -> {v['q90_drop7']} / {v['q90_drop14']} | "
              f"q97 {v['q97_full']} -> {v['q97_drop7']} / {v['q97_drop14']}", flush=True)

    # --- ablation: no-history features, fold C
    if not a.quick:
        print("--- ablation: no-history quantile model, fold C", flush=True)
        fc, vs, ve = FOLDS[2][1], FOLDS[2][2], FOLDS[2][3]
        fit = train[train["pay_date"] <= fc].copy()
        val = train[(train["pay_date"] >= vs) & (train["pay_date"] <= ve)].copy()
        Xfit, _, _ = build_features(fit, fit)
        Xval, _, _ = build_features(fit, val)
        # keep only decision-time features (drop all history/TE/stage columns)
        keep = ["pkg_goods_cnt", "weight", "pay_hour", "pay_dow",
                "days_since_start", "gap_h", "is_air", "has_combine_type"] + CAT_COLS
        m = lgbm_quantile(Xfit[keep], np.log(np.clip(fit[LABEL].values, 1, None)),
                          0.90, n_est=cfg["n_est"], seed=42)
        pred = np.exp(m.predict(Xval[keep]))
        yval = val[LABEL].values
        gval = val["lgs_company_nm"].values
        results["ablations"]["no_history_q90_raw"] = score_f4(gval, yval, pred)
        cal, _, _ = calibrate_delta(pred, yval, gval)
        results["ablations"]["no_history_q90_cal"] = score_f4(gval, yval, cal)
        print("  no-history q90 raw:", results["ablations"]["no_history_q90_raw"], flush=True)
        print("  no-history q90 cal:", results["ablations"]["no_history_q90_cal"], flush=True)

        # --- ablation: drop-tail quantile fitting, fold C
        print("--- ablation: quantile fit drops last 7d, fold C", flush=True)
        r2 = run_fold(train, fc, vs, ve, dict(cfg, drop_tail_days=7))
        r2.pop("val_pred_q90_cal")
        results["ablations"]["drop7d_foldC"] = r2["scores"]
        print("  drop7d q90_cal_delta:", r2["scores"]["q90_cal_delta"], flush=True)
        print("  drop7d spread:", r2["scores"]["q90_cal_delta_spread"], flush=True)

        # --- CatBoost tau=0.90 blend, fold C
        try:
            print("--- CatBoost tau=0.90, fold C", flush=True)
            t1 = time.time()
            mcb = catboost_quantile(Xfit, np.log(np.clip(fit[LABEL].values, 1, None)),
                                    0.90, n_est=cfg["n_est"], seed=42)
            pred_cb = np.exp(mcb.predict(Xval))
            results["ablations"]["catboost_q90_raw"] = score_f4(gval, yval, pred_cb)
            print(f"  catboost q90 raw: {results['ablations']['catboost_q90_raw']} "
                  f"({time.time()-t1:.0f}s)", flush=True)
            # blend with the LightGBM q90 from the main fold-C run
            # (recompute lgbm q90 quickly from stored models is not possible here,
            #  so blend against the no-history lgbm pred is NOT valid; instead
            #  blend catboost with the calibrated full-history lgbm predictions
            #  by refitting lgbm q90 on full features)
            ml = lgbm_quantile(Xfit, np.log(np.clip(fit[LABEL].values, 1, None)),
                               0.90, n_est=cfg["n_est"], seed=42)
            pred_lgb = np.exp(ml.predict(Xval))
            for w in (0.3, 0.5):
                blend = (1 - w) * pred_lgb + w * pred_cb
                cal_b, _, _ = calibrate_delta(blend, yval, gval)
                key = f"blend_catboost_w{w}_cal"
                results["ablations"][key] = score_f4(gval, yval, cal_b)
                print(f"  blend w={w} cal: {results['ablations'][key]}", flush=True)
        except Exception as e:
            results["ablations"]["catboost_error"] = str(e)
            print("  catboost failed:", e, flush=True)

    results["total_seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"saved {a.out} in {results['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
