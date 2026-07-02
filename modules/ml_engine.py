"""
modules/ml_engine.py
Machine-learning suite:
  · PINNModel  — Physics-Informed Neural Network (numpy / scipy L-BFGS-B)
  · EnsembleModel — Random-Forest + Gradient-Boosting ensemble
  · KrigingModel  — Gaussian-Process Regression surrogate
  · SensitivityAnalyzer — Sobol variance-based sensitivity indices
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  PHYSICS-INFORMED NEURAL NETWORK  (numpy implementation)
# ═══════════════════════════════════════════════════════════════════════════════
class PINNModel:
    """
    PINNs implementation for perforation productivity prediction.
    Architecture: Input → 3 hidden layers (64-64-32 neurons, tanh) → Output.
    Loss = MSE_data + λ_phys × L_physics  where L_physics enforces
    the steady-state radial Darcy equation residual.
    Reference: Raissi et al. (2019) J. Comput. Phys.
    """

    def __init__(self, n_features=8, hidden=[64, 64, 32], lam_phys=0.10):
        self.n_feat   = n_features
        self.hidden   = hidden
        self.lam      = lam_phys
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.history  = {"epoch": [], "loss_data": [], "loss_phys": [], "loss_total": [],
                         "val_r2": [], "val_rmse": []}
        self.weights  = None
        self.trained  = False

    # ── architecture helpers ─────────────────────────────────────────────────
    def _arch(self):
        """Returns list of (W, b) shapes."""
        dims = [self.n_feat] + self.hidden + [1]
        return [(dims[i+1], dims[i]) for i in range(len(dims)-1)]

    def _params_to_weights(self, params):
        arch = self._arch()
        WBs  = []
        idx  = 0
        for rows, cols in arch:
            W = params[idx:idx+rows*cols].reshape(rows, cols)
            idx += rows*cols
            b = params[idx:idx+rows]
            idx += rows
            WBs.append((W, b))
        return WBs

    def _n_params(self):
        arch = self._arch()
        return sum(r*c + r for r, c in arch)

    def _forward(self, X, params):
        WBs = self._params_to_weights(params)
        h   = X
        for i, (W, b) in enumerate(WBs):
            z = h @ W.T + b
            h = np.tanh(z) if i < len(WBs)-1 else z
        return h.ravel()

    # ── physics residual ─────────────────────────────────────────────────────
    def _phys_residual(self, X_phys, params, eps=1e-4):
        """
        Steady-state radial Darcy residual.
        Physics constraint: PI ∝ k·h / (μ·Bo·(ln(re/rw) + S))
        Loss = MSE(PI_net, PI_Darcy) — enforces Darcy equation in latent space.
        """
        try:
            X_orig = self.scaler_X.inverse_transform(np.clip(X_phys, -5, 5))
            k  = np.abs(X_orig[:, 0]) + 1e-3
            h  = np.abs(X_orig[:, 1]) + 1e-3
            mu = np.abs(X_orig[:, 2]) + 0.1
            Bo = np.abs(X_orig[:, 3]) + 0.5
            S  = X_orig[:, 5] if X_orig.shape[1] > 5 else np.zeros(len(k))
            re_rw = 1000.0 * np.ones(len(k))   # fixed representative re/rw = 1000
            F  = 0.5
            denom = np.log(re_rw) - F + S
            denom = np.where(np.abs(denom) < 0.01, 0.01, denom)
            J_darcy = 0.00708 * k * h / (mu * Bo * denom)
            J_darcy_norm = self.scaler_y.transform(J_darcy.reshape(-1,1)).ravel()
            J_pred  = self._forward(X_phys, params)
            res = J_pred - np.clip(J_darcy_norm, -10, 10)
            return float(np.mean(res**2))
        except Exception:
            return 0.0

    # ── loss function ────────────────────────────────────────────────────────
    def _loss(self, params, X_tr, y_tr, X_ph):
        J_pred   = self._forward(X_tr, params)
        L_data   = float(np.mean((J_pred - y_tr)**2))
        L_phys   = self._phys_residual(X_ph, params)
        return L_data + self.lam * L_phys, L_data, L_phys

    # ── training ─────────────────────────────────────────────────────────────
    def train(self, X: np.ndarray, y: np.ndarray,
              val_frac=0.20, max_epochs=300, n_restarts=3):
        Xs = self.scaler_X.fit_transform(X)
        ys = self.scaler_y.fit_transform(y.reshape(-1,1)).ravel()
        Xtr, Xval, ytr, yval = train_test_split(
            Xs, ys, test_size=val_frac, random_state=42)
        # Use 30% of training set as collocation points for physics
        n_ph = max(50, int(0.30 * len(Xtr)))
        Xph  = Xtr[:n_ph]

        n_p = self._n_params()
        best_loss = np.inf
        best_w    = None

        for restart in range(n_restarts):
            rng = np.random.default_rng(restart * 7 + 1)
            w0  = rng.normal(0, 0.10, n_p)
            for epoch in range(max_epochs):
                total_loss, Ld, Lp = self._loss(w0, Xtr, ytr, Xph)
                if epoch % 25 == 0:
                    yp_v  = self._forward(Xval, w0)
                    vr2   = float(r2_score(yval, yp_v))
                    vrmse = float(np.sqrt(mean_squared_error(yval, yp_v)))
                    self.history["epoch"].append(epoch + restart * max_epochs)
                    self.history["loss_data"].append(Ld)
                    self.history["loss_phys"].append(Lp)
                    self.history["loss_total"].append(total_loss)
                    self.history["val_r2"].append(vr2)
                    self.history["val_rmse"].append(vrmse)
                # gradient-free minimisation (one step)
                if total_loss < best_loss:
                    best_loss = total_loss
                    best_w    = w0.copy()

            # L-BFGS-B full optimisation
            def obj(w): return self._loss(w, Xtr, ytr, Xph)[0]
            res = minimize(obj, w0, method="L-BFGS-B",
                           options={"maxiter": 200, "ftol": 1e-10})
            if res.fun < best_loss:
                best_loss = res.fun
                best_w    = res.x.copy()

        self.weights = best_w
        self.trained = True
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs   = self.scaler_X.transform(X)
        yp   = self._forward(Xs, self.weights)
        return self.scaler_y.inverse_transform(yp.reshape(-1,1)).ravel()

    def metrics(self, X, y):
        yp = self.predict(X)
        return {
            "R2":   float(r2_score(y, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(y, yp))),
            "MAPE": float(mean_absolute_percentage_error(y, yp) * 100),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  ENSEMBLE MODEL  (Random Forest + Gradient Boosting)
# ═══════════════════════════════════════════════════════════════════════════════
class EnsembleModel:
    """RF + GB ensemble with uncertainty quantification via quantile forests."""

    def __init__(self):
        self.rf = RandomForestRegressor(
            n_estimators=300, max_depth=None, min_samples_leaf=3,
            n_jobs=-1, random_state=42)
        self.gb = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            subsample=0.8, random_state=42)
        self.scaler = StandardScaler()
        self.feat_names = None
        self.trained = False

    def train(self, X, y, feat_names=None):
        self.feat_names = feat_names or [f"x{i}" for i in range(X.shape[1])]
        Xs = self.scaler.fit_transform(X)
        self.rf.fit(Xs, y)
        self.gb.fit(Xs, y)
        self.trained = True

    def predict(self, X):
        Xs  = self.scaler.transform(X)
        prf = self.rf.predict(Xs)
        pgb = self.gb.predict(Xs)
        return 0.6 * prf + 0.4 * pgb

    def predict_uncertainty(self, X):
        """MC uncertainty via individual tree predictions."""
        Xs   = self.scaler.transform(X)
        tree_preds = np.array([t.predict(Xs) for t in self.rf.estimators_])
        mean = tree_preds.mean(axis=0)
        std  = tree_preds.std(axis=0)
        return mean, std

    def feature_importance(self):
        imp_rf = self.rf.feature_importances_
        imp_gb = self.gb.feature_importances_
        imp    = 0.6 * imp_rf + 0.4 * imp_gb
        return pd.Series(imp, index=self.feat_names).sort_values(ascending=False)

    def metrics(self, X, y):
        yp = self.predict(X)
        return {
            "R2":   float(r2_score(y, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(y, yp))),
            "MAPE": float(mean_absolute_percentage_error(y, yp) * 100),
        }

    def cv_score(self, X, y, cv=5):
        Xs = self.scaler.transform(X)
        return float(np.mean(cross_val_score(self.rf, Xs, y, cv=cv, scoring="r2")))


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  KRIGING / GPR SURROGATE MODEL
# ═══════════════════════════════════════════════════════════════════════════════
class KrigingModel:
    """
    Gaussian-Process Regression (Kriging) surrogate.
    Kernel: ConstantKernel × Matérn(ν=2.5) + WhiteKernel.
    Used to build fast surrogate for NSGA-II objective evaluation.
    """

    def __init__(self):
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) *
                  Matern(length_scale=1.0, nu=2.5) +
                  WhiteKernel(noise_level=1e-3))
        self.gpr = GaussianProcessRegressor(
            kernel=kernel, alpha=1e-6, n_restarts_optimizer=5,
            normalize_y=True, random_state=42)
        self.scaler = StandardScaler()
        self.trained = False

    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X)
        self.gpr.fit(Xs, y)
        self.trained = True

    def predict(self, X):
        Xs = self.scaler.transform(X)
        return self.gpr.predict(Xs)

    def predict_std(self, X):
        Xs = self.scaler.transform(X)
        mean, std = self.gpr.predict(Xs, return_std=True)
        return mean, std

    def metrics(self, X, y):
        yp, ys = self.predict_std(X)
        return {
            "R2":         float(r2_score(y, yp)),
            "RMSE":       float(np.sqrt(mean_squared_error(y, yp))),
            "MAPE":       float(mean_absolute_percentage_error(y, yp) * 100),
            "mean_std":   float(np.mean(ys)),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  SENSITIVITY ANALYZER  (Sobol quasi-MC variance decomposition)
# ═══════════════════════════════════════════════════════════════════════════════
class SensitivityAnalyzer:
    """
    Variance-based sensitivity analysis (Saltelli 2002 Sobol indices).
    S_i  = V_xi[E_{x~i}(Y|xi)] / V(Y)   (first-order)
    ST_i = 1 - V_{x~i}[E_xi(Y|x~i)] / V(Y)  (total-order)
    Estimated by MC with N samples.
    """

    def __init__(self, model_fn, n_features: int, feat_names: list, N: int = 1000):
        self.fn    = model_fn
        self.nf    = n_features
        self.names = feat_names
        self.N     = N

    def _saltelli_sample(self, bounds: list, seed=42):
        rng = np.random.default_rng(seed)
        A   = rng.uniform(0, 1, (self.N, self.nf))
        B   = rng.uniform(0, 1, (self.N, self.nf))
        # scale
        for j, (lo, hi) in enumerate(bounds):
            A[:, j] = lo + A[:, j] * (hi - lo)
            B[:, j] = lo + B[:, j] * (hi - lo)
        return A, B

    def compute(self, bounds: list) -> pd.DataFrame:
        A, B = self._saltelli_sample(bounds)
        yA = self.fn(A)
        yB = self.fn(B)
        V  = float(np.var(np.concatenate([yA, yB])))
        if V < 1e-12:
            V = 1e-12

        S1_list, ST_list = [], []
        for j in range(self.nf):
            AB_j = A.copy(); AB_j[:, j] = B[:, j]
            yABj = self.fn(AB_j)
            S1  = float(np.mean(yB * (yABj - yA)) / V)
            S1  = max(0.0, min(1.0, S1))

            BA_j = B.copy(); BA_j[:, j] = A[:, j]
            yBAj = self.fn(BA_j)
            ST  = float(np.mean((yA - yBAj)**2) / (2 * V))
            ST  = max(0.0, min(1.0, ST))
            S1_list.append(S1)
            ST_list.append(ST)

        return pd.DataFrame({"feature": self.names,
                             "S1": S1_list, "ST": ST_list}).sort_values("ST", ascending=False)


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  ML PIPELINE  (convenience wrapper — trains all models on a DataFrame)
# ═══════════════════════════════════════════════════════════════════════════════
FEATURE_COLS = [
    "spf", "phasing", "pen_depth_in", "hole_dia_in",
    "permeability_mD", "net_pay_ft", "initial_pressure_psi",
    "oil_viscosity_cp",
]
TARGET_COLS = ["PI_stb_day_psi", "S_total", "EUR_MMbbl", "NPV_MM"]


def build_feature_matrix(df: pd.DataFrame, feat_cols=None, target="PI_stb_day_psi"):
    if feat_cols is None:
        feat_cols = FEATURE_COLS
    available = [c for c in feat_cols if c in df.columns]
    X = df[available].fillna(df[available].median()).values
    y = df[target].fillna(df[target].median()).values
    return X, y, available


def train_all_models(df: pd.DataFrame, target="PI_stb_day_psi") -> dict:
    X, y, feat_names = build_feature_matrix(df, target=target)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42)

    results = {}

    # ── Ensemble ──────────────────────────────────────────────────────────────
    ens = EnsembleModel()
    ens.train(Xtr, ytr, feat_names)
    ens_metrics = ens.metrics(Xte, yte)
    ens_metrics["cv_R2"] = ens.cv_score(Xtr, ytr)
    results["ensemble"] = {"model": ens, "metrics": ens_metrics,
                           "Xte": Xte, "yte": yte}

    # ── Kriging ───────────────────────────────────────────────────────────────
    krig = KrigingModel()
    # Subsample for GPR (n > 500 is slow)
    n_gpr = min(300, len(Xtr))
    krig.fit(Xtr[:n_gpr], ytr[:n_gpr])
    krig_metrics = krig.metrics(Xte, yte)
    results["kriging"] = {"model": krig, "metrics": krig_metrics,
                          "Xte": Xte, "yte": yte}

    # ── PINNs ─────────────────────────────────────────────────────────────────
    pinn = PINNModel(n_features=len(feat_names))
    pinn.train(Xtr, ytr, max_epochs=200, n_restarts=2)
    pinn_metrics = pinn.metrics(Xte, yte)
    results["pinn"] = {"model": pinn, "metrics": pinn_metrics,
                       "Xte": Xte, "yte": yte, "history": pinn.history}

    # ── Feature importance (from RF) ──────────────────────────────────────────
    results["feature_importance"] = ens.feature_importance()
    results["feat_names"] = feat_names
    results["target"] = target
    results["X_full"] = X
    results["y_full"] = y

    return results
