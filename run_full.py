"""run_full.py — F4 full-data run (run on Ray's Mac).

Produces the submission file `submission.csv` (pkg_no,pred_hours) from the
FULL training/test CSVs. One self-contained script + model.py in the same
folder. LightGBM first; falls back to sklearn HistGradientBoosting if
LightGBM is not installed; optional CatBoost blend with --use-catboost.

Recipe (validated on time-based walk-forward folds of the sample):
  * features: decision-time columns + historical aggregates keyed by the day
    each label/stage became known (sign_date / stage completion day); a row
    sees only what was knowable before its decision moment (issue_time).
    Train / validation / test share this one semantics — no split-date filter.
  * LightGBM quantile models, tau = 0.85/0.90/0.93/0.97 on log(hours)
  * per-carrier calibration: tau choice + additive delta, searched on
    Sep 11-12 and scored honestly on Sep 13 (never the same rows),
    shrinkage scored inside the objective; final models trained on all
    training data, calibration transferred (tau choice + delta only).
  * tail-censoring probe (probe_labels.py): late-pay tails are NOT
    systematically shorter at tau <= 0.97, so --drop-tail-days stays 0.
  * --history-mode paydate keeps the old pay-date-keyed tables for an
    old-vs-new comparison only; the submission path is knowable.

Usage (from the folder containing train/test CSVs, model.py, run_full.py):
  pip install -r requirements.txt
  python3 run_full.py --train train_202608_0920.csv --test test_202609.csv --out submission.csv
Self-test on the small samples first:
  python3 run_full.py --sample
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

import model as M

TAUS = [0.85, 0.90, 0.93, 0.97]
FOLD_FIT_CUTOFF = "2026-09-10"
CAL_VAL_START = "2026-09-11"
CAL_VAL_END = "2026-09-13"
# stage timestamps needed (only for historical aggregates, never per-parcel)
STAGE_COLS = ["goods_send_time", "takeoff_time", "customs_clear_time", "accept_time"]
CAT_DTYPE_COLS = ["shpp_country_nm", "shpp_prvn_nm", "shpp_city_nm", "stk_cate_tp_nm",
                  "shpp_chnl", "lgs_company_nm", "combine_flag", "combine_type",
                  "start_airport_cd", "end_airport_cd", "mode_category", "pay_mthd",
                  "business_tp", "operation_type", "route_cat", "sale_area",
                  "send_country_nm", "shpp_post_no"]
# merge-key columns converted to stable int32 codes (train-based mapping;
# unseen test codes -> -1, i.e. "no history", handled by hierarchical backoff)
CODE_COLS = ["lgs_company_nm", "shpp_prvn_nm", "stk_cate_tp_nm", "shpp_chnl",
             "shpp_city_nm", "shpp_post_no"]


def log(msg, t0=None):
    ts = f"[{time.time()-t0:7.1f}s]" if t0 is not None else ""
    print(f"{ts} {msg}", flush=True)


def load_full(path, is_train):
    usecols = list(M.DECISION_COLS)
    if is_train:
        usecols += STAGE_COLS + [M.LABEL]
    dtype = {c: "category" for c in CAT_DTYPE_COLS if c in usecols}
    dtype["pkg_goods_cnt"] = "int32"
    dtype["weight"] = "float32"
    if is_train:
        dtype[M.LABEL] = "float32"
    df = pd.read_csv(path, usecols=usecols, dtype=dtype)
    df["pay_time"] = pd.to_datetime(df["pay_time"])
    df["issue_time"] = pd.to_datetime(df["issue_time"])
    for c in STAGE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def encode_keys(train, test):
    """Stable int32 codes for merge-key columns (mapping from full train)."""
    maps = {}
    for c in CODE_COLS:
        cats = pd.Index(train[c].astype(str).unique())
        mp = {v: i for i, v in enumerate(cats)}
        maps[c] = mp
        train[c] = train[c].astype(str).map(mp).fillna(-1).astype("int32")
        test[c] = test[c].astype(str).map(mp).fillna(-1).astype("int32")
    return maps


class QuantileEngine:
    """LightGBM first, sklearn HistGradientBoosting fallback, same interface."""
    def __init__(self, n_est, num_leaves, min_data_in_leaf, learning_rate,
                 seed=42, force_hgb=False):
        self.params = dict(n_est=n_est, num_leaves=num_leaves,
                           min_data_in_leaf=min_data_in_leaf,
                           learning_rate=learning_rate, seed=seed)
        self.engine = "hgb" if force_hgb else "lightgbm"
        if not force_hgb:
            try:
                import lightgbm  # noqa: F401
            except ImportError:
                self.engine = "hgb"
                print("WARNING: lightgbm not installed, using sklearn "
                      "HistGradientBoosting (slower).", flush=True)

    def fit(self, X, y_log, tau):
        if self.engine == "lightgbm":
            return M.lgbm_quantile(X, y_log, tau, **self.params)
        return M.hgb_quantile(X, y_log, tau, seed=self.params["seed"])

    def predict(self, model, X):
        if self.engine == "lightgbm":
            return model.predict(X)
        return M._hgb_predict(model, X)


def fit_quantiles(engine, X, y, taus, keep_idx=None):
    """Train one quantile model per tau on log(y). keep_idx: row positions to
    KEEP for quantile fitting (censoring tail handling); None keeps all."""
    Xq = X if keep_idx is None else X.iloc[keep_idx]
    yq = y if keep_idx is None else y[keep_idx]
    models = {}
    for tau in taus:
        models[tau] = engine.fit(Xq, np.log(np.clip(yq, 1, None)), tau)
    return models


def predict_quantiles(engine, models, X):
    return {tau: np.exp(engine.predict(m, X)) for tau, m in models.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train_202608_0920.csv")
    ap.add_argument("--test", default="test_202609.csv")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--n-est", type=int, default=300)
    ap.add_argument("--num-leaves", type=int, default=63)
    ap.add_argument("--min-data-in-leaf", type=int, default=100)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--drop-tail-days", type=int, default=0,
                    help="drop last N days of fit data when fitting quantiles "
                         "(probe found no need: default 0)")
    ap.add_argument("--history-mode", default="knowable",
                    choices=["knowable", "paydate"],
                    help="knowable: history keyed by label-known day "
                         "(submission path); paydate: legacy pay-date tables "
                         "(old-vs-new comparison only)")
    ap.add_argument("--use-catboost", action="store_true")
    ap.add_argument("--force-hgb", action="store_true",
                    help="test the sklearn fallback even if lightgbm exists")
    ap.add_argument("--sample", action="store_true",
                    help="self-test on train_sample.csv / test_sample.csv")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    t0 = time.time()
    if a.sample:
        a.train, a.test, a.out = "train_sample.csv", "test_sample.csv", "submission_sample.csv"
        a.n_est = min(a.n_est, 300)
        print("SAMPLE MODE: small files, quick end-to-end check", flush=True)
    if a.force_hgb:
        print("NOTE: --force-hgb: testing the sklearn fallback path.", flush=True)

    log(f"loading train {a.train}", t0)
    train = load_full(a.train, is_train=True)
    log(f"loading test {a.test}", t0)
    test = load_full(a.test, is_train=False)
    log(f"train rows={len(train):,} test rows={len(test):,}", t0)
    train = M.add_time_features(train)
    train = M.add_stage_durations(train)
    test = M.add_time_features(test)
    maps = encode_keys(train, test)
    carrier_names = {i: c for c, i in maps["lgs_company_nm"].items()}
    log("coded merge keys (unseen test codes -> -1)", t0)

    engine = QuantileEngine(a.n_est, a.num_leaves, a.min_data_in_leaf,
                            a.learning_rate, seed=a.seed, force_hgb=a.force_hgb)
    log(f"engine: {engine.engine}", t0)

    # ---- step 1: fold model for calibration (fit <= Sep 10, val Sep 11-13)
    # Calibration is SEARCHED on Sep 11-12 and scored HONESTLY on Sep 13
    # (never the same rows); the Sep 11-13 overall score is reference only.
    log("STEP 1/4 fold model for calibration", t0)
    fit_f = train[train["pay_date"] <= FOLD_FIT_CUTOFF].copy()
    val = train[(train["pay_date"] >= CAL_VAL_START) &
                (train["pay_date"] <= CAL_VAL_END)].copy()
    log(f"  fold fit n={len(fit_f):,} val n={len(val):,}", t0)
    lk_f = M.build_lookups(
        fit_f,
        before=(CAL_VAL_START if a.history_mode == "paydate" else None),
        history_mode=a.history_mode)
    Xfit_f, _, _ = M.apply_features(lk_f, fit_f)
    Xval, _, _ = M.apply_features(lk_f, val)
    yfit_f = fit_f[M.LABEL].values.astype(float)
    yval = val[M.LABEL].values.astype(float)
    gval = val["lgs_company_nm"].values
    keep_idx = None
    if a.drop_tail_days:
        cut = pd.Timestamp(FOLD_FIT_CUTOFF) - pd.Timedelta(days=a.drop_tail_days)
        keep_idx = np.where(fit_f["pay_date"].values <= np.datetime64(cut))[0]
        log(f"  quantile fitting drops last {a.drop_tail_days}d "
            f"(n={len(keep_idx):,})", t0)
    fold_models = fit_quantiles(engine, Xfit_f, yfit_f, TAUS, keep_idx)
    qval = predict_quantiles(engine, fold_models, Xval)
    if a.use_catboost:
        qval = _blend_catboost_q90(a, Xfit_f, yfit_f, Xval, qval, t0)
    s_mask = (val["pay_date"] < pd.Timestamp(CAL_VAL_END)).values
    h_mask = (val["pay_date"] == pd.Timestamp(CAL_VAL_END)).values
    q_s = {t: p[s_mask] for t, p in qval.items()}
    y_s, g_s = yval[s_mask], gval[s_mask]
    tau_pred, tau_choice = M.calibrate_tau_choice(q_s, y_s, g_s, TAUS)
    cal_val, delta, gdelta = M.calibrate_delta(tau_pred, y_s, g_s)
    sc_s = M.score_f4(g_s, y_s, cal_val)
    log(f"  search window Sep 11-12 (calibrated): A={sc_s['A']:.2f} B={sc_s['B']:.2f} "
        f"ME={sc_s['ME']:.2f} pen_on={sc_s['pen_ontime']:.2f} pen_sev={sc_s['pen_severe']:.2f}", t0)
    # honest Sep 13 + reference Sep 11-13 with the searched tau/delta
    def _apply_cal(mask):
        gg = gval[mask]
        full = np.empty(int(mask.sum()))
        for c in np.unique(gg):
            idx = gg == c
            full[idx] = qval[tau_choice.get(c, 0.90)][mask][idx] + delta.get(c, gdelta)
        return full
    cal_h = _apply_cal(h_mask)
    sc_h = M.score_f4(gval[h_mask], yval[h_mask], cal_h)
    log(f"  HONEST Sep 13 (calibrated): A={sc_h['A']:.2f} B={sc_h['B']:.2f} "
        f"ME={sc_h['ME']:.2f} pen_on={sc_h['pen_ontime']:.2f} pen_sev={sc_h['pen_severe']:.2f}", t0)
    log(f"  per-carrier honest: {M.per_carrier_table(gval[h_mask], yval[h_mask], cal_h)}", t0)
    cal_r = _apply_cal(np.ones(len(val), dtype=bool))
    sc_r = M.score_f4(gval, yval, cal_r)
    log(f"  reference Sep 11-13 (calibrated): A={sc_r['A']:.2f} B={sc_r['B']:.2f} "
        f"ME={sc_r['ME']:.2f} pen_on={sc_r['pen_ontime']:.2f} pen_sev={sc_r['pen_severe']:.2f}", t0)
    log(f"  tau_choice={tau_choice}", t0)
    log(f"  delta={ {carrier_names.get(k, k): round(v, 1) for k, v in delta.items()} }", t0)
    del Xfit_f, Xval, fold_models, lk_f

    # ---- step 2: final models on all training data
    log("STEP 2/4 final models on all training data", t0)
    lk_all = M.build_lookups(train, history_mode=a.history_mode)
    Xall, _, _ = M.apply_features(lk_all, train)
    yall = train[M.LABEL].values.astype(float)
    keep_idx_all = None
    if a.drop_tail_days:
        cut = train["pay_date"].max() - pd.Timedelta(days=a.drop_tail_days)
        keep_idx_all = np.where(train["pay_date"].values <= np.datetime64(cut))[0]
    final_models = fit_quantiles(engine, Xall, yall, TAUS, keep_idx_all)
    log(f"  trained {len(TAUS)} quantile models on n={len(yall):,}", t0)
    # keep Xall/yall alive for the optional CatBoost blend in step 3

    # ---- step 3: predict test, apply calibration
    log("STEP 3/4 predict test + apply calibration", t0)
    Xtest, _, _ = M.apply_features(lk_all, test)
    qtest = predict_quantiles(engine, final_models, Xtest)
    if a.use_catboost:
        # blend CatBoost q90 (trained on ALL train data) into the 0.90 member
        # FIX (2026-12-07): guard the import like step 1 does — previously
        # this crashed with ModuleNotFoundError after the final models were
        # already trained when CatBoost was not installed.
        try:
            import catboost  # noqa: F401
        except ImportError:
            print("WARNING: --use-catboost but catboost is not installed, skipping.",
                  flush=True)
        else:
            mcb = M.catboost_quantile(Xall, np.log(np.clip(yall, 1, None)),
                                      0.90, n_est=a.n_est, seed=a.seed)
            qtest[0.90] = 0.7 * qtest[0.90] + 0.3 * np.exp(M.catboost_predict(mcb, Xtest))
    del Xall
    gtest = test["lgs_company_nm"].values
    pred = np.empty(len(test), dtype=float)
    for code in np.unique(gtest):
        idx = gtest == code
        tau = tau_choice.get(code, 0.90)
        pred[idx] = qtest[tau][idx] + delta.get(code, gdelta)
    pred = np.clip(pred, 1.0, 2160.0)
    assert np.isfinite(pred).all() and (pred > 0).all()
    del Xtest, qtest, lk_all
    log(f"  pred hours: mean={pred.mean():.1f} median={np.median(pred):.1f} "
        f"p90={np.percentile(pred, 90):.1f} min={pred.min():.1f} max={pred.max():.1f}", t0)

    # ---- step 4: write submission + checks
    log("STEP 4/4 write submission", t0)
    out = pd.DataFrame({"pkg_no": test["pkg_no"].values, "pred_hours": pred})
    assert out["pkg_no"].is_unique, "duplicate pkg_no!"
    assert len(out) == len(test), "row count mismatch!"
    assert set(out["pkg_no"]) == set(test["pkg_no"])
    out.to_csv(a.out, index=False)
    log(f"wrote {a.out}: {len(out):,} rows", t0)
    log(f"TOTAL TIME {(time.time()-t0)/60:.1f} min", t0)
    print("DONE. Send the submission file back for a final format check.", flush=True)


def _blend_catboost_q90(a, Xfit, yfit, Xtarget, qpreds, t0):
    """Train CatBoost tau=0.90 on (Xfit, yfit), blend w=0.3 into the 0.90
    member of qpreds (predictions on Xtarget). Returns updated qpreds."""
    try:
        import catboost  # noqa: F401
    except ImportError:
        print("WARNING: --use-catboost but catboost is not installed, skipping.",
              flush=True)
        return qpreds
    log("  training CatBoost tau=0.90 for blending", t0)
    m = M.catboost_quantile(Xfit, np.log(np.clip(yfit, 1, None)),
                            0.90, n_est=a.n_est, seed=a.seed)
    qpreds[0.90] = 0.7 * qpreds[0.90] + 0.3 * np.exp(M.catboost_predict(m, Xtarget))
    return qpreds


if __name__ == "__main__":
    main()
