"""
run_enhanced_models.py
=================================================================================
Example / entry-point script demonstrating the enhanced ML suite
(modules/ml_engine_enhanced.py) developed in the independent statistical audit
of PerfoSim Pro v2.2 (see: PerfoSim_Pro_ML_Evaluation_Report.docx).

IMPORTANT: run this from the perfosim_v2/ project root (the folder that
contains this file, modules/, app.py, and config.py):

    cd perfosim_v2
    python run_enhanced_models.py

Do NOT copy this script's imports into modules/ml_engine.py itself — ml_engine.py
and ml_engine_enhanced.py are library modules and must stay free of any script-level
usage code, or you will create a circular import.
"""

import pandas as pd

from modules.data_gen import NigerDeltaDataGenerator
from modules.simulator import CoupledSimulator
from modules.ml_engine import train_all_models
from modules.ml_engine_enhanced import train_all_models_enhanced, compare_to_baseline

TARGETS = ["PI_stb_day_psi", "S_total", "EUR_MMbbl", "NPV_MM"]


def build_dataset(n_samples=1500, seed=42) -> pd.DataFrame:
    """Regenerate the synthetic Niger Delta well population + run it through the
    coupled flow/geomechanics simulator to compute the four KPI targets."""
    gen = NigerDeltaDataGenerator(n_samples=n_samples, seed=seed)
    design_df = gen.generate()
    sim = CoupledSimulator()
    rows = [sim.run_well(design_df.iloc[i].to_dict()) for i in range(len(design_df))]
    return pd.concat([design_df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def main():
    print("Building dataset...")
    df = build_dataset()
    print(f"  -> {df.shape[0]} wells x {df.shape[1]} columns\n")

    for target in TARGETS:
        print(f"===== {target} =====")

        enhanced = train_all_models_enhanced(df, target=target)
        rec = enhanced["recommended"]
        print(f"  Recommended enhanced model : {rec}")
        print(f"  Enhanced R2 / RMSE          : "
              f"{enhanced[rec]['metrics']['R2']:.4f} / {enhanced[rec]['metrics']['RMSE']:.4f}")

        baseline = train_all_models(df, target=target)  # your existing shipped trainer
        sig = compare_to_baseline(enhanced, baseline, target=target)
        print(f"  Best baseline model         : {sig['best_baseline']} "
              f"(R2={sig['baseline_R2']:.4f})")
        print(f"  Paired t-test p / Wilcoxon p: {sig['t_p']:.4g} / {sig['wilcoxon_p']:.4g}")
        print(f"  Significant at a=0.05?      : {'YES' if sig['t_p'] < 0.05 else 'no'}\n")


if __name__ == "__main__":
    main()
