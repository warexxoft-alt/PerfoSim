"""
modules/ml_engine_enhanced.py
=================================================================================
Enhanced machine-learning suite for PerfoSim Pro v2.2 — drop-in extension of
modules/ml_engine.py, developed following an independent statistical audit
(see: PerfoSim_Pro_ML_Evaluation_Report.docx).

Adds four new surrogate models validated to significantly outperform the
shipped baselines on the Niger Delta benchmark dataset:

  · TunedRandomForest      — RandomizedSearchCV-tuned Random Forest
  · XGBoostModel           — regularized gradient-boosted trees (XGBoost)
  · EnhancedKrigingModel   — kernel-searched GPR, n_train 300 -> 600
  · StackingEnsembleModel  — RF + GB + XGBoost -> RidgeCV meta-learner

Recommended routing (validated on n=1500 synthetic wells, 80/20 split + 10-fold CV):
  · PI_stb_day_psi, EUR_MMbbl, NPV_MM  -> EnhancedKrigingModel   (R2 +1.1-1.2 pp, RMSE -39% to -41%, p<0.005)
  · S_total                            -> StackingEnsembleModel (R2 +0.47 pp, Wilcoxon p<0.001)

Usage:
    from modules.ml_engine_enhanced import train_all_models_enhanced
    results = train_all_models_enhanced(df, target="PI_stb_day_psi")
"""

import os
import sys

# ── make this file runnable regardless of the working directory it's launched
#    from, as long as it stays alongside ml_engine.py inside a `modules/`
#    package folder (i.e. .../perfosim_v2/modules/ml_engine_enhanced.py).
#    This adds the PROJECT ROOT (the parent of `modules/`) to sys.path so
#    `from modules.ml_engine import ...` resolves no matter where you run
#    `python ml_engine_enhanced.py` (or import it) from.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error,
                              explained_variance_score)

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    from modules.ml_engine import build_feature_matrix, FEATURE_COLS, TARGET_COLS
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Could not import 'modules.ml_engine'. This file must be placed inside "
        "your PerfoSim Pro project at:  perfosim_v2/modules/ml_engine_enhanced.py "
        "(i.e. in the SAME folder as the existing ml_engine.py). "
        "It cannot be run standalone from an arbitrary folder like Downloads, "
        "because it reuses build_feature_matrix()/FEATURE_COLS/TARGET_COLS from "
        "your existing ml_engine.py. Move the file into modules/ and re-run."
    ) from e

RANDOM_STATE = 42


# ═══════════════════════════════════════════════════════════════════════════════
# STATISTICAL EVALUATION UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════
def smape(y_true, y_pred):
    """Symmetric MAPE — numerically stable when y_true contains near-zero values
    (unlike ordinary MAPE, which explodes; see EUR_MMbbl in the evaluation report)."""
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom < 1e-9, 1e-9, denom)
    return float(np.mean(2 * np.abs(y_pred - y_true) / denom) * 100)


def gof_battery(y_true, y_pred, n_params):
    """
    Full goodness-of-fit and statistical-significance battery:
      R2, Adjusted R2, RMSE, MAE, SMAPE, Explained Variance,
      AIC / BIC (Gaussian-likelihood approximation),
      Pearson r + two-tailed p-value,
      paired t-test (actual vs. predicted -> tests systematic bias),
      Kolmogorov-Smirnov test (distributional agreement),
      Shapiro-Wilk normality test of residuals.
    """
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    n = len(y_true)
    resid = y_true - y_pred
    ss_res = float(np.sum(resid ** 2))
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (n - 1) / max(n - n_params - 1, 1)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    sigma2 = ss_res / n if ss_res > 0 else 1e-12
    loglik = -n / 2 * np.log(2 * np.pi * sigma2) - ss_res / (2 * sigma2)
    aic = 2 * n_params - 2 * loglik
    bic = n_params * np.log(n) - 2 * loglik
    pear_r, pear_p = stats.pearsonr(y_true, y_pred)
    t_stat, t_p = stats.ttest_rel(y_true, y_pred)
    ks_stat, ks_p = stats.ks_2samp(y_true, y_pred)
    samp = resid if n <= 5000 else np.random.choice(resid, 5000, replace=False)
    try:
        sw_stat, sw_p = stats.shapiro(samp)
    except Exception:
        sw_stat, sw_p = np.nan, np.nan
    return dict(R2=float(r2), Adj_R2=float(adj_r2), RMSE=rmse, MAE=mae,
                SMAPE=smape(y_true, y_pred), ExplVar=float(explained_variance_score(y_true, y_pred)),
                AIC=float(aic), BIC=float(bic),
                Pearson_r=float(pear_r), Pearson_p=float(pear_p),
                Paired_t_stat=float(t_stat), Paired_t_p=float(t_p),
                KS_stat=float(ks_stat), KS_p=float(ks_p),
                Shapiro_W=float(sw_stat) if sw_stat == sw_stat else None,
                Shapiro_p=float(sw_p) if sw_p == sw_p else None)


def kfold_cv(estimator_factory, X, y, k=10, random_state=RANDOM_STATE):
    """k-fold CV returning per-fold R2/RMSE arrays. estimator_factory() must return
    a fresh unfitted sklearn-compatible estimator (so each fold trains from scratch)."""
    kf = KFold(n_splits=k, shuffle=True, random_state=random_state)
    r2s, rmses = [], []
    for tr, te in kf.split(X):
        est = estimator_factory()
        est.fit(X[tr], y[tr])
        yp = est.predict(X[te])
        r2s.append(r2_score(y[te], yp))
        rmses.append(float(np.sqrt(mean_squared_error(y[te], yp))))
    return np.array(r2s), np.array(rmses)


def paired_significance(resid_a, resid_b):
    """Paired t-test + Wilcoxon signed-rank test comparing two |residual| arrays
    (e.g., baseline model vs. enhanced model on the same test split)."""
    n = min(len(resid_a), len(resid_b))
    a, b = np.abs(resid_a[:n]), np.abs(resid_b[:n])
    t_stat, t_p = stats.ttest_rel(a, b)
    try:
        w_stat, w_p = stats.wilcoxon(a, b)
    except Exception:
        w_stat, w_p = np.nan, np.nan
    return dict(t_stat=float(t_stat), t_p=float(t_p), wilcoxon_stat=w_stat, wilcoxon_p=w_p)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. TUNED RANDOM FOREST
# ═══════════════════════════════════════════════════════════════════════════════
class TunedRandomForest:
    """RandomizedSearchCV-tuned Random Forest (12 draws x 5-fold internal CV)."""

    PARAM_GRID = {"n_estimators": [200, 400, 600], "max_depth": [None, 10, 20, 30],
                  "min_samples_leaf": [1, 2, 3, 5], "max_features": ["sqrt", "log2", 1.0]}

    def __init__(self, n_iter=12, cv=5):
        self.n_iter = n_iter
        self.cv = cv
        self.scaler = StandardScaler()
        self.model = None
        self.best_params_ = None
        self.trained = False

    def train(self, X, y):
        Xs = self.scaler.fit_transform(X)
        search = RandomizedSearchCV(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
                                     self.PARAM_GRID, n_iter=self.n_iter, cv=self.cv,
                                     scoring="r2", random_state=RANDOM_STATE, n_jobs=-1)
        search.fit(Xs, y)
        self.model = search.best_estimator_
        self.best_params_ = search.best_params_
        self.trained = True
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

    def metrics(self, X, y):
        yp = self.predict(X)
        return gof_battery(y, yp, n_params=X.shape[1])


# ═══════════════════════════════════════════════════════════════════════════════
# 2. XGBOOST MODEL
# ═══════════════════════════════════════════════════════════════════════════════
class XGBoostModel:
    """Regularized gradient-boosted trees (XGBoost). Falls back gracefully if
    the xgboost package is unavailable in the deployment environment."""

    def __init__(self, n_estimators=500, max_depth=6, learning_rate=0.03,
                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.1):
        if not _HAS_XGB:
            raise ImportError("xgboost is not installed. `pip install xgboost` to use XGBoostModel.")
        self.scaler = StandardScaler()
        self.model = xgb.XGBRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                       learning_rate=learning_rate, subsample=subsample,
                                       colsample_bytree=colsample_bytree, reg_lambda=reg_lambda,
                                       reg_alpha=reg_alpha, random_state=RANDOM_STATE, n_jobs=-1)
        self.trained = False

    def train(self, X, y):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        self.trained = True
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

    def feature_importance(self, feat_names):
        return pd.Series(self.model.feature_importances_, index=feat_names).sort_values(ascending=False)

    def metrics(self, X, y):
        yp = self.predict(X)
        return gof_battery(y, yp, n_params=X.shape[1])


# ═══════════════════════════════════════════════════════════════════════════════
# 3. ENHANCED KRIGING  (kernel search + larger training set)
# ═══════════════════════════════════════════════════════════════════════════════
class EnhancedKrigingModel:
    """
    Gaussian-Process surrogate with automatic kernel selection across
    Matern(nu=2.5), Matern(nu=1.5), and RBF (each + WhiteKernel), and a larger
    default training-set cap (600 vs. the shipped 300) — validated to reduce
    RMSE by 39-41% on PI / EUR / NPV vs. the shipped fixed-kernel/300-point Kriging
    (paired t-test p < 0.005, Wilcoxon p < 0.0001; see evaluation report Table 6).
    """

    def __init__(self, n_train_cap=600, n_restarts=3):
        self.n_train_cap = n_train_cap
        self.n_restarts = n_restarts
        self.scaler = StandardScaler()
        self.gpr = None
        self.best_kernel_name = None
        self.trained = False

    def _kernels(self):
        return {
            "Matern2.5": ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(1e-3),
            "Matern1.5": ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1e-3),
            "RBF": ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0) + WhiteKernel(1e-3),
        }

    def fit(self, X, y, X_val=None, y_val=None):
        Xs = self.scaler.fit_transform(X)
        n_tr = min(self.n_train_cap, len(Xs))
        if X_val is None:
            # internal 80/20 split purely for kernel selection
            Xtr, Xval, ytr, yval = train_test_split(Xs[:n_tr] if n_tr < len(Xs) else Xs,
                                                      y[:n_tr] if n_tr < len(y) else y,
                                                      test_size=0.2, random_state=RANDOM_STATE)
        else:
            Xtr, ytr = Xs[:n_tr], y[:n_tr]
            Xval, yval = self.scaler.transform(X_val), y_val

        best_r2, best_model, best_name = -np.inf, None, None
        for name, kernel in self._kernels().items():
            gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-6,
                                            n_restarts_optimizer=self.n_restarts,
                                            normalize_y=True, random_state=RANDOM_STATE)
            gpr.fit(Xtr, ytr)
            r2v = r2_score(yval, gpr.predict(Xval))
            if r2v > best_r2:
                best_r2, best_model, best_name = r2v, gpr, name

        # refit best kernel on the full capped training set
        final_kernel = self._kernels()[best_name]
        self.gpr = GaussianProcessRegressor(kernel=final_kernel, alpha=1e-6,
                                             n_restarts_optimizer=self.n_restarts,
                                             normalize_y=True, random_state=RANDOM_STATE)
        self.gpr.fit(Xs[:n_tr], y[:n_tr])
        self.best_kernel_name = best_name
        self.trained = True
        return self

    def predict(self, X):
        return self.gpr.predict(self.scaler.transform(X))

    def predict_std(self, X):
        return self.gpr.predict(self.scaler.transform(X), return_std=True)

    def metrics(self, X, y):
        yp = self.predict(X)
        m = gof_battery(y, yp, n_params=8)
        m["best_kernel"] = self.best_kernel_name
        return m


# ═══════════════════════════════════════════════════════════════════════════════
# 4. STACKING ENSEMBLE  (RF + GB + XGBoost -> Ridge meta-learner)
# ═══════════════════════════════════════════════════════════════════════════════
class StackingEnsembleModel:
    """
    Three-learner stacked ensemble (RandomForest + GradientBoosting + XGBoost,
    combined by a 5-fold cross-validated RidgeCV meta-learner). Validated as the
    top performer for S_total (Total Skin Factor), where no single learner family
    captures all skin sub-components (S_H, S_V, S_wb, S_damage, S_nondarcy) equally
    well (R2 +0.47pp vs. shipped baseline; Wilcoxon p < 0.001; see report Sec. 5.2).
    """

    def __init__(self, cv=5):
        self.scaler = StandardScaler()
        estimators = [
            ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                          random_state=RANDOM_STATE, n_jobs=-1)),
            ("gb", GradientBoostingRegressor(n_estimators=250, learning_rate=0.05,
                                              max_depth=4, random_state=RANDOM_STATE)),
        ]
        if _HAS_XGB:
            estimators.append(("xgb", xgb.XGBRegressor(n_estimators=300, max_depth=5,
                                                         learning_rate=0.05,
                                                         random_state=RANDOM_STATE, n_jobs=-1)))
        self.model = StackingRegressor(estimators=estimators, final_estimator=RidgeCV(), cv=cv, n_jobs=-1)
        self.trained = False

    def train(self, X, y):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        self.trained = True
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

    def metrics(self, X, y):
        yp = self.predict(X)
        return gof_battery(y, yp, n_params=X.shape[1])


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PIPELINE WRAPPER  — trains + statistically evaluates every enhanced model
# ═══════════════════════════════════════════════════════════════════════════════
# Recommended production routing per KPI, derived from the significance testing
# in the accompanying evaluation report (Table 6).
RECOMMENDED_MODEL = {
    "PI_stb_day_psi": "kriging",
    "S_total":        "stacking",
    "EUR_MMbbl":      "kriging",
    "NPV_MM":         "kriging",
}


def train_all_models_enhanced(df: pd.DataFrame, target: str = "PI_stb_day_psi",
                               n_splits_cv: int = 10) -> dict:
    """
    Trains all four enhanced models plus a 10-fold CV pass, returning a results
    dict with fitted models, held-out GOF batteries, and CV summaries — structured
    to mirror modules.ml_engine.train_all_models() for drop-in compatibility.
    """
    X, y, feat_names = build_feature_matrix(df, target=target)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

    results = {}

    rf = TunedRandomForest().train(Xtr, ytr)
    m = rf.metrics(Xte, yte)
    r2s, rmses = kfold_cv(lambda: RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1,
                                                         **rf.best_params_), X, y, n_splits_cv)
    m.update(CV_R2_mean=float(r2s.mean()), CV_R2_std=float(r2s.std()),
              CV_RMSE_mean=float(rmses.mean()), CV_RMSE_std=float(rmses.std()))
    results["rf_tuned"] = {"model": rf, "metrics": m}

    if _HAS_XGB:
        xgbm = XGBoostModel().train(Xtr, ytr)
        m = xgbm.metrics(Xte, yte)
        r2s, rmses = kfold_cv(lambda: xgb.XGBRegressor(n_estimators=500, max_depth=6,
                                                         learning_rate=0.03, subsample=0.8,
                                                         colsample_bytree=0.8, reg_lambda=1.0,
                                                         reg_alpha=0.1, random_state=RANDOM_STATE,
                                                         n_jobs=-1), X, y, n_splits_cv)
        m.update(CV_R2_mean=float(r2s.mean()), CV_R2_std=float(r2s.std()),
                  CV_RMSE_mean=float(rmses.mean()), CV_RMSE_std=float(rmses.std()))
        results["xgboost"] = {"model": xgbm, "metrics": m}

    krig = EnhancedKrigingModel().fit(Xtr, ytr)
    m = krig.metrics(Xte, yte)
    results["kriging"] = {"model": krig, "metrics": m}

    stack = StackingEnsembleModel().train(Xtr, ytr)
    m = stack.metrics(Xte, yte)
    results["stacking"] = {"model": stack, "metrics": m}

    results["recommended"] = RECOMMENDED_MODEL.get(target, "kriging")
    results["feat_names"] = feat_names
    results["target"] = target
    results["Xte"] = Xte
    results["yte"] = yte
    return results


def compare_to_baseline(enhanced_results: dict, baseline_results: dict, target: str) -> dict:
    """Statistically compares the recommended enhanced model against the shipped
    baseline (as returned by modules.ml_engine.train_all_models), via paired
    t-test and Wilcoxon signed-rank test on the matched test-set residuals."""
    rec = enhanced_results["recommended"]
    enh_model = enhanced_results[rec]["model"]
    Xte, yte = enhanced_results["Xte"], enhanced_results["yte"]
    yp_enh = enh_model.predict(Xte)

    # pick best baseline by R2 among ensemble/kriging/pinn
    best_base_name, best_base_r2 = None, -np.inf
    for name in ["ensemble", "kriging", "pinn"]:
        if name in baseline_results:
            r2v = baseline_results[name]["metrics"]["R2"]
            if r2v > best_base_r2:
                best_base_r2, best_base_name = r2v, name
    yp_base = baseline_results[best_base_name]["model"].predict(Xte)

    sig = paired_significance(yte - yp_base, yte - yp_enh)
    sig.update(target=target, enhanced_model=rec, best_baseline=best_base_name,
               enhanced_R2=float(r2_score(yte, yp_enh)), baseline_R2=float(best_base_r2))
    return sig
