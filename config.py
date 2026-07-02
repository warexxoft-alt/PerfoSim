"""
config.py — PerfoSim Pro v2 Global Configuration
Niger Delta Perforation & Hydraulic Fracturing Optimization Framework
"""

APP_TITLE   = "PerfoSim Pro v2 — Niger Delta Perf & HF Optimization"
APP_SUB     = "Real-Data Upload · Coupled Simulation · PINNs · NSGA-II · 2D–9D Visualization"
VERSION     = "2.0.0"

# ─── Supported Upload Formats ────────────────────────────────────────────────
SUPPORTED_FORMATS = {
    ".csv":    "CSV Tabular Data",
    ".xlsx":   "Excel 2007+ Workbook",
    ".xls":    "Excel Legacy Workbook",
    ".las":    "LAS Well Log (CWLS 2.0/3.0)",
    ".grdecl": "Eclipse / INTERSECT Grid (GRDECL)",
    ".GRDECL": "Eclipse / INTERSECT Grid (GRDECL)",
    ".npy":    "NumPy Binary Array",
    ".npz":    "NumPy Compressed Archive",
    ".dcm":    "DICOM CT Core Scan",
    ".dcom":   "DICOM CT Core Scan",
    ".jpg":    "JPEG Core / Seismic Image",
    ".jpeg":   "JPEG Core / Seismic Image",
    ".png":    "PNG Core / Seismic Image",
    ".img":    "Raw Binary Image",
    ".nic":    "Nexus Reservoir Simulator Input",
    ".txt":    "Whitespace-Delimited Text Table",
    ".dat":    "Whitespace-Delimited Data File",
}

# ─── LAS Mnemonic → Standard Column Mapping ──────────────────────────────────
LAS_MAP = {
    "DEPT": "depth_ft",   "DEPTH": "depth_ft",   "MD": "depth_ft",
    "GR":   "GR_api",     "GRGC": "GR_api",      "SGR": "GR_api",
    "RT":   "Rt_ohmm",    "ILD":  "Rt_ohmm",     "AT90": "Rt_ohmm",
    "NPHI": "NPHI_pu",    "CNLS": "NPHI_pu",     "TNPH": "NPHI_pu",
    "RHOB": "RHOB_gcc",   "ZDEN": "RHOB_gcc",    "RHOZ": "RHOB_gcc",
    "DT":   "DT_usft",    "DTCO": "DT_usft",     "AC":   "DT_usft",
    "CAL":  "CAL_in",     "CALI": "CAL_in",
    "SP":   "SP_mv",
    "PORO": "porosity",   "PHIE": "porosity",    "PHI": "porosity",
    "PERM": "permeability_mD", "PERMX": "permeability_mD",
    "SW":   "Sw_frac",    "SWAT": "Sw_frac",
}

# ─── CSV / Excel Standard Column Aliases ────────────────────────────────────
CSV_MAP = {
    # Reservoir
    "K":         "permeability_mD",   "PERM": "permeability_mD",
    "PHI":       "porosity",          "PORO": "porosity",
    "H":         "net_pay_ft",        "PAY":  "net_pay_ft",
    "PI":        "initial_pressure_psi", "PRES": "initial_pressure_psi",
    "T":         "temperature_F",     "TEMP": "temperature_F",
    "MUO":       "oil_viscosity_cp",  "VISC": "oil_viscosity_cp",
    "API":       "oil_API",
    "GOR":       "GOR_scf_stb",
    # Perforation
    "SPF":       "spf",               "SHOTS": "spf",
    "PHASE":     "phasing",           "PHASING": "phasing",
    "PEN":       "pen_depth_in",      "PENETRATION": "pen_depth_in",
    "DIAM":      "hole_dia_in",       "HOLE_DIA": "hole_dia_in",
    "UB":        "underbalance_psi",
    # Production
    "QO":        "q_oil_stbd",        "QOIL": "q_oil_stbd",
    "QW":        "q_water_stbd",
    "QG":        "q_gas_mscfd",
    "WC":        "water_cut",
    "BHFP":      "BHFP_psi",
    # Geomechanics
    "UCS":       "UCS_MPa",
    "E":         "youngs_modulus_GPa",
    "NU":        "poisson_ratio",
    "SIGMA_H":   "min_h_stress_psi",  "SH": "min_h_stress_psi",
    "SIGMA_V":   "overburden_psi",
}

# ─── Karakas-Tariq (1992) Coefficients — SPE-18247 ───────────────────────────
KT_COEFF = {
    60:  {"a1":0.322,"a2":-0.874,"b1":-1.525,"b2":0.0923,"b3":1.191,"c1":0.148,"c2":1.905},
    90:  {"a1":0.422,"a2":-0.314,"b1":-1.869,"b2":0.0634,"b3":1.268,"c1":0.290,"c2":0.800},
    120: {"a1":0.500,"a2":-0.221,"b1":-2.025,"b2":0.1038,"b3":1.295,"c1":0.373,"c2":0.200},
    135: {"a1":0.505,"a2":-0.188,"b1":-2.055,"b2":0.1100,"b3":1.302,"c1":0.360,"c2":0.150},
    180: {"a1":0.500,"a2":-0.111,"b1":-2.091,"b2":0.1465,"b3":1.310,"c1":0.649,"c2":0.000},
}

# ─── Default Simulation Parameters ───────────────────────────────────────────
DEFAULT_RES = {
    "permeability_mD": 150.0,    "k_vertical_mD": 15.0,
    "porosity": 0.22,            "net_pay_ft": 25.0,
    "initial_pressure_psi": 3500.0, "pore_pressure_psi": 3325.0,
    "temperature_F": 180.0,      "oil_viscosity_cp": 2.5,
    "oil_fvf": 1.25,             "drainage_radius_ft": 1320.0,
    "wellbore_radius_ft": 0.354, "total_compressibility": 1.5e-5,
    "damage_skin": 4.0,          "oil_API": 35.0,  "GOR_scf_stb": 400.0,
}
DEFAULT_PERF = {
    "spf": 12.0, "phasing": 60.0, "pen_depth_in": 18.0,
    "hole_dia_in": 0.45, "underbalance_psi": -500.0,
    "cluster_spacing_ft": 30.0, "n_clusters": 4.0, "n_stages": 20.0,
}
DEFAULT_GEO = {
    "UCS_MPa": 25.0, "youngs_modulus_GPa": 15.0, "poisson_ratio": 0.28,
    "min_h_stress_psi": 4200.0, "max_h_stress_psi": 5000.0,
    "overburden_psi": 6000.0,   "biot_coefficient": 0.85,
    "friction_angle_deg": 30.0,
}
DEFAULT_ECON = {
    "oil_price_usd": 70.0, "opex_per_stb": 8.0, "discount_rate": 0.10,
}

# ─── Hydraulic Fracturing Defaults ───────────────────────────────────────────
DEFAULT_HF = {
    # Treatment design
    "pump_rate_bpm": 30.0,          # bbl/min
    "pad_volume_bbl": 500.0,        # barrels of pad fluid
    "total_fluid_bbl": 3000.0,      # total slurry volume
    "fluid_viscosity_cp": 200.0,    # fracturing fluid viscosity (crosslinked gel)
    "fluid_density_ppg": 8.5,       # lb/gal
    # Proppant
    "proppant_mass_klbs": 400.0,    # klb total proppant
    "proppant_density_gcc": 2.65,   # specific gravity (Ottawa sand ≈ 2.65)
    "proppant_diam_in": 0.025,      # grain diameter (20/40 mesh ≈ 0.025 in)
    "proppant_pack_perm_mD": 80000.0, # pack permeability at reference stress
    "proppant_pack_phi": 0.35,      # pack porosity
    # Geometry targets
    "target_xf_ft": 500.0,         # target fracture half-length
    "target_hf_ft": 80.0,          # target fracture height
    "closure_stress_psi": 4200.0,  # minimum horizontal stress (= closure)
    # Leak-off
    "leakoff_coeff_ft_sqrtmin": 0.002,  # CL — total leak-off coefficient
    "spurt_loss_gal_ft2": 0.05,
    # Model selection
    "model": "PKN",                 # PKN / KGD / Radial
}

# ─── Optimisation Bounds ─────────────────────────────────────────────────────
OPT_BOUNDS = {
    "spf":               (4,   20),
    "phasing":           (60, 180),
    "pen_depth_in":      (12,  30),
    "hole_dia_in":       (0.32, 0.75),
    "underbalance_psi": (-1500, 300),
    "cluster_spacing_ft":(15,   50),
    "n_clusters":        (2,     8),
}

# ─── Industry Benchmarks ─────────────────────────────────────────────────────
BENCHMARKS = {
    "skin":           {"optimal":-2.0,"good":0.0,"industry_avg":5.0,"poor":15.0,
                       "source":"SPE-196009; SPE-162990; Baigelan et al.(2023)"},
    "PI_stb_day_psi": {"excellent":8.0,"good":4.0,"industry_avg":2.5,"poor":0.8,
                       "source":"SPE-140437 (SPDC Agbada Fm)"},
    "EUR_MMbbl":      {"top_quartile":18.0,"median":8.0,"p10":2.5,
                       "source":"Rystad Energy Nigeria 2023"},
    "NPV_MM":         {"top_quartile":45.0,"median":22.0,"p10":8.0,
                       "source":"Wood Mackenzie Nigeria 2023"},
    "FDI":            {"target":0.10,"acceptable":0.25,"poor":0.50,
                       "source":"Wen et al.(2025) SPE-222015"},
    "recovery_factor":{"optimized":0.42,"water_flood":0.35,"primary":0.20,
                       "source":"NUPRC 2023"},
    "ML_R2":          {"target":0.95,"acceptable":0.85,
                       "source":"Nemati et al.(2025) SPE-221145"},
    # HF benchmarks
    "Fcd":            {"optimal":1.6,"good":5.0,"poor":0.1,
                       "source":"Cinco-Ley & Samaniego(1981); Prats(1961)"},
    "PI_frac_mult":   {"excellent":4.0,"good":2.5,"typical":1.8,"poor":1.2,
                       "source":"SPE-18247; Economides & Nolte (2000)"},
}

LIT_STUDIES = [
    {"study":"Karakas & Tariq (1992)","journal":"SPE-18247","PI_improvement_pct":22,"skin_reduction_pct":38},
    {"study":"McLeod (1983)",          "journal":"JPT",       "PI_improvement_pct":15,"skin_reduction_pct":60},
    {"study":"Baigelan et al.(2023)", "journal":"SPE-212235","PI_improvement_pct":31,"skin_reduction_pct":72},
    {"study":"Wen et al.(2025)",       "journal":"SPE-222015","PI_improvement_pct":41,"skin_reduction_pct":83},
    {"study":"Nemati et al.(2025)",    "journal":"SPE-221145","PI_improvement_pct":28,"skin_reduction_pct":65},
    {"study":"Zhou et al.(2025)",      "journal":"SPE-221893","PI_improvement_pct":19,"skin_reduction_pct":44},
    {"study":"Tan et al.(2024)",       "journal":"SPE-218906","PI_improvement_pct":35,"skin_reduction_pct":70},
    {"study":"This Study (PerfoSim Pro v2)","journal":"In Progress","PI_improvement_pct":None,"skin_reduction_pct":None},
]

COLORS = {
    "primary":"#2E75B6","secondary":"#1B8A8A","accent":"#FF7F0E",
    "good":"#28A745","warning":"#FFC107","danger":"#DC3545",
    "bg":"#0E1117","card":"#1E2130",
}
PLOTLY_THEME = "plotly_dark"
CSCALES = {"PI":"Plasma","EUR":"Viridis","NPV":"RdYlGn","skin":"RdYlGn_r",
           "risk":"Reds","hf":"Turbo","pressure":"Hot"}
