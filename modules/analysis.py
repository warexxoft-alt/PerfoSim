"""
modules/analysis.py
Performance metrics evaluation, benchmark comparison, and results tabulation.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
from config import BENCHMARKS, LIT_STUDIES


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  PERFORMANCE METRICS
# ═══════════════════════════════════════════════════════════════════════════════
class PerformanceMetrics:
    """Compute all KPI metrics from simulated results DataFrame."""

    METRIC_DEFS = {
        "PI_stb_day_psi":    ("Productivity Index",       "STB/day/psi",  "max"),
        "S_total":           ("Total Skin Factor",         "–",            "min"),
        "EUR_MMbbl":         ("Estimated Ultimate Recov.", "MMbbl",        "max"),
        "NPV_MM":            ("Net Present Value",         "M$",           "max"),
        "FDI":               ("Fluid Divergence Index",    "–",            "min"),
        "sand_risk":         ("Sand Production Risk",      "ratio",        "min"),
        "recovery_factor":   ("Recovery Factor",           "fraction",     "max"),
        "completion_cost_MM":("Completion Cost",           "M$",           "min"),
        "damage_index":      ("Damage Index",              "–",            "min"),
    }

    def summary_table(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for col, (name, unit, direction) in self.METRIC_DEFS.items():
            if col not in df.columns:
                continue
            v = df[col].dropna()
            rows.append({
                "Metric":    name,
                "Symbol":    col,
                "Unit":      unit,
                "Min":       round(float(v.min()), 4),
                "P25":       round(float(v.quantile(0.25)), 4),
                "Median":    round(float(v.median()), 4),
                "Mean":      round(float(v.mean()), 4),
                "P75":       round(float(v.quantile(0.75)), 4),
                "Max":       round(float(v.max()), 4),
                "Std":       round(float(v.std()), 4),
                "Optimal":   "↑ Max" if direction == "max" else "↓ Min",
            })
        return pd.DataFrame(rows)

    def ml_metrics_table(self, ml_results: dict, target: str) -> pd.DataFrame:
        rows = []
        for model_name in ["ensemble", "kriging", "pinn"]:
            if model_name not in ml_results:
                continue
            m = ml_results[model_name]["metrics"]
            row = {"Model": model_name.capitalize(), "Target": target,
                   "R²": round(m.get("R2", 0), 4),
                   "RMSE": round(m.get("RMSE", 0), 4),
                   "MAPE (%)": round(m.get("MAPE", 0), 2)}
            if model_name == "ensemble":
                row["CV R²"] = round(m.get("cv_R2", 0), 4)
            if model_name == "kriging":
                row["Mean σ"] = round(m.get("mean_std", 0), 4)
            rows.append(row)
        return pd.DataFrame(rows)

    def optimization_table(self, pareto_df: pd.DataFrame) -> pd.DataFrame:
        if pareto_df is None or len(pareto_df) == 0:
            return pd.DataFrame()
        stat_cols = [c for c in pareto_df.columns if "(" in c or c in
                     ["SPF","Pen_in","Phasing","CS_ft","N_clust"]]
        rows = []
        for col in stat_cols:
            if col not in pareto_df.columns:
                continue
            v = pareto_df[col].dropna()
            rows.append({"Variable/Objective": col,
                "Min": round(float(v.min()), 3),
                "Mean": round(float(v.mean()), 3),
                "Max": round(float(v.max()), 3),
                "Std": round(float(v.std()), 3)})
        return pd.DataFrame(rows)

    def compute_improvement(self, before: float, after: float,
                             higher_is_better=True) -> dict:
        if before == 0:
            return {"absolute": after, "pct": 0.0, "improved": False}
        diff = after - before
        pct  = diff / abs(before) * 100
        improved = (diff > 0) if higher_is_better else (diff < 0)
        return {"absolute": round(diff, 4),
                "pct": round(pct, 2),
                "improved": bool(improved)}


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  BENCHMARK COMPARATOR
# ═══════════════════════════════════════════════════════════════════════════════
class BenchmarkComparator:
    """Compare study results against published benchmarks and literature."""

    def compare_scalar(self, study_val: float, metric_key: str) -> pd.DataFrame:
        if metric_key not in BENCHMARKS:
            return pd.DataFrame()
        bm = BENCHMARKS[metric_key]
        rows = []
        for k, v in bm.items():
            if k in ("source",):
                continue
            rows.append({
                "Benchmark Category": k.replace("_", " ").title(),
                "Value": v,
                "Source": bm.get("source", "—"),
            })
        df = pd.DataFrame(rows)
        df["This Study"] = study_val
        df["Δ (Study – Benchmark)"] = (study_val - df["Value"]).round(3)
        def status(row):
            delta = row["Δ (Study – Benchmark)"]
            opt = {"PI_stb_day_psi": "max", "EUR_MMbbl": "max", "NPV_MM": "max",
                   "recovery_factor": "max", "ML_R2": "max",
                   "skin": "min", "FDI": "min"}.get(metric_key, "max")
            if opt == "max":
                return "✅ Better" if delta > 0 else ("⚠️ At par" if abs(delta) < 0.5 else "❌ Below")
            else:
                return "✅ Better" if delta < 0 else ("⚠️ At par" if abs(delta) < 0.5 else "❌ Below")
        df["Status"] = df.apply(status, axis=1)
        return df

    def literature_table(self) -> pd.DataFrame:
        return pd.DataFrame(LIT_STUDIES).rename(columns={
            "study": "Study / Authors",
            "journal": "Reference",
            "PI_improvement_pct": "PI Improvement (%)",
            "skin_reduction_pct": "Skin Reduction (%)",
        })

    def skin_improvement_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute skin improvement vs. baseline for different phasing/SPF combos."""
        rows = []
        for ph in sorted(df["phasing"].unique()):
            for spf in sorted(df["spf"].unique()):
                sub = df[(df["phasing"]==ph) & (df["spf"]==spf)]
                if len(sub) < 3:
                    continue
                mean_s  = sub["S_total"].mean()
                mean_pi = sub["PI_stb_day_psi"].mean()
                rows.append({"Phasing (°)": int(ph), "SPF": int(spf),
                              "Mean S_total": round(mean_s, 2),
                              "Mean PI": round(mean_pi, 3)})
        return pd.DataFrame(rows).sort_values("Mean S_total")

    def percentile_rank(self, study_val: float, benchmark_dict: dict) -> str:
        vals = sorted(v for k, v in benchmark_dict.items() if k != "source")
        n    = len(vals)
        if n == 0:
            return "N/A"
        rank = sum(study_val > v for v in vals)
        pct  = int(rank / n * 100)
        if pct >= 75:
            tier = "Top Quartile"
        elif pct >= 50:
            tier = "Above Median"
        elif pct >= 25:
            tier = "Below Median"
        else:
            tier = "Bottom Quartile"
        return f"P{pct} — {tier}"


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  RESULTS TABULATOR  (formatted output tables)
# ═══════════════════════════════════════════════════════════════════════════════
class ResultsTabulator:

    def best_designs_table(self, df: pd.DataFrame, n_top=10) -> pd.DataFrame:
        """Top-N designs ranked by composite score."""
        if "PI_stb_day_psi" not in df.columns:
            return df.head(n_top)
        score = (
            (df["PI_stb_day_psi"]  / df["PI_stb_day_psi"].max()) * 0.30 +
            (df["EUR_MMbbl"]       / df["EUR_MMbbl"].max())       * 0.25 +
            (df["NPV_MM"]          / df["NPV_MM"].max())          * 0.25 +
            (1 - df["S_total"].clip(0) / df["S_total"].clip(0).max()) * 0.10 +
            (1 - df["FDI"]         / df["FDI"].max())             * 0.05 +
            (1 - df["sand_risk"]   / df["sand_risk"].max())       * 0.05
        )
        df2 = df.copy()
        df2["Composite Score"] = score.round(4)
        display_cols = ["spf","phasing","pen_depth_in","permeability_mD","net_pay_ft",
                        "PI_stb_day_psi","S_total","EUR_MMbbl","NPV_MM",
                        "FDI","sand_risk","Composite Score"]
        available = [c for c in display_cols if c in df2.columns]
        return df2.nlargest(n_top, "Composite Score")[available].reset_index(drop=True)

    def sensitivity_summary(self, sobol_df: pd.DataFrame) -> pd.DataFrame:
        df = sobol_df.copy()
        df["Interaction (ST-S1)"] = (df["ST"] - df["S1"]).round(4)
        df["Rank"] = range(1, len(df)+1)
        df["Importance"] = df["ST"].apply(lambda v:
            "Critical (>0.3)" if v > 0.3 else
            ("High (0.1–0.3)"  if v > 0.1 else
             ("Moderate (0.05–0.1)" if v > 0.05 else "Low (<0.05)")))
        return df.round(4)

    def model_comparison_table(self, ml_results: dict, target: str) -> pd.DataFrame:
        pm = PerformanceMetrics()
        tbl = pm.ml_metrics_table(ml_results, target)
        # Add benchmark column
        tbl["Benchmark R²"] = BENCHMARKS["ML_R2"]["target"]
        tbl["Meets Target?"] = tbl["R²"].apply(
            lambda v: "✅ Yes" if v >= BENCHMARKS["ML_R2"]["target"] else "❌ No")
        return tbl

    def optimization_summary(self, pareto_df: pd.DataFrame,
                              best_balanced: pd.Series = None) -> pd.DataFrame:
        if pareto_df is None or len(pareto_df) == 0:
            return pd.DataFrame()
        obj_cols = [c for c in pareto_df.columns if "(" in c]
        design_cols = ["SPF","Pen_in","Phasing","CS_ft","N_clust"]
        design_cols = [c for c in design_cols if c in pareto_df.columns]
        summary_data = []
        for col in obj_cols:
            v = pareto_df[col]
            best_row = pareto_df.loc[v.idxmax() if "NPV" in col or "PI" in col
                                     or "EUR" in col else v.idxmin()]
            row = {"Objective": col,
                   "Pareto Min": round(v.min(), 3),
                   "Pareto Mean": round(v.mean(), 3),
                   "Pareto Max": round(v.max(), 3)}
            if best_balanced is not None and col in best_balanced.index:
                row["Balanced Solution"] = round(best_balanced[col], 3)
            summary_data.append(row)
        return pd.DataFrame(summary_data)

    def full_results_export(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean DataFrame ready for Excel export."""
        export_cols = {
            "spf": "SPF (shots/ft)",
            "phasing": "Phasing (°)",
            "pen_depth_in": "Penetration Depth (in)",
            "hole_dia_in": "Hole Diameter (in)",
            "underbalance_psi": "Underbalance (psi)",
            "permeability_mD": "Permeability (mD)",
            "net_pay_ft": "Net Pay (ft)",
            "initial_pressure_psi": "Initial Pressure (psi)",
            "PI_stb_day_psi": "PI (STB/day/psi)",
            "S_total": "Skin Factor (Total)",
            "S_KT": "Skin (K&T Perf.)",
            "S_damage": "Skin (Damage)",
            "EUR_MMbbl": "EUR (MMbbl)",
            "NPV_MM": "NPV (M$)",
            "ROI": "ROI",
            "payback_yr": "Payback (yr)",
            "FDI": "Fluid Divergence Index",
            "sand_risk": "Sand Risk Factor",
            "damage_index": "Damage Index",
            "recovery_factor": "Recovery Factor",
        }
        available = {k: v for k, v in export_cols.items() if k in df.columns}
        return df[list(available.keys())].rename(columns=available).round(4)
