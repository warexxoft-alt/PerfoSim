"""
PerfoSim Pro v2 — app.py
Niger Delta Perforation & Hydraulic Fracturing Optimization Framework
11-page Streamlit application with real-data upload support.

Run: streamlit run app.py
"""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore")

import io
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from config import (APP_TITLE, APP_SUB, VERSION, BENCHMARKS, LIT_STUDIES,
                    DEFAULT_RES, DEFAULT_PERF, DEFAULT_GEO, DEFAULT_ECON,
                    DEFAULT_HF, OPT_BOUNDS, SUPPORTED_FORMATS, COLORS, PLOTLY_THEME)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="PerfoSim Pro v2", page_icon="🛢️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
[data-testid="stSidebar"]{background:#0E1117}
.kpi-card{background:#1E2130;border-radius:10px;padding:14px 18px;margin:5px 0;
          border-left:4px solid #2E75B6}
.kpi-title{color:#AAAAAA;font-size:11px;text-transform:uppercase;letter-spacing:1px}
.kpi-val  {color:#FFFFFF;font-size:24px;font-weight:700;margin:3px 0}
.kpi-unit {color:#888;font-size:10px}
.sec-hdr  {background:linear-gradient(90deg,#1F4E79,#1B6B6B);color:white;
           padding:9px 16px;border-radius:7px;font-size:15px;font-weight:600;
           margin-bottom:10px}
.upload-box{border:2px dashed #2E75B6;border-radius:10px;padding:20px;
            text-align:center;color:#AAAAAA;margin:10px 0}
.fmt-badge{background:#2E75B6;color:white;padding:2px 8px;border-radius:12px;
           font-size:11px;margin:2px;display:inline-block}
</style>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
PAGES = ["🏠 Dashboard","📂 Data Hub","🔍 Data Explorer",
         "⚙️ Perforation Simulation","💧 HF Design & DFIT",
         "🧠 ML & PINNs","🎯 NSGA-II Optimization",
         "🌐 2D–9D Visualization","📈 Performance Metrics",
         "🏆 Benchmark Comparison","🔬 Results Analysis"]

with st.sidebar:
    st.markdown("<h2 style='color:#2E75B6;margin:0'>🛢️ PerfoSim Pro</h2>",
                unsafe_allow_html=True)
    st.markdown(f"<p style='color:#666;font-size:11px;margin:2px 0 14px'>v{VERSION}</p>",
                unsafe_allow_html=True)
    st.divider()
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown("**🔧 Reservoir Parameters**")
    k_in  = st.number_input("k (mD)",      1.0, 5000.0, 150.0, 10.0)
    h_in  = st.number_input("h (ft)",       5.0,  150.0,  25.0,  5.0)
    Pi_in = st.number_input("Pᵣ (psi)",  1000.0, 8000.0,3500.0,100.0)
    st.markdown("**🎯 Perforation Design**")
    spf_in= st.select_slider("SPF", [4,8,12,16,20], 12)
    ph_in = st.select_slider("Phasing (°)", [60,90,120,135,180], 60)
    pen_in= st.slider("Pen. Depth (in)", 12.0, 30.0, 18.0, 0.5)
    ub_in = st.slider("Underbalance (psi)", -1500, 300, -500, 50)
    st.markdown("**💧 HF Quick Settings**")
    qi_in = st.slider("Pump Rate (bpm)", 5.0, 80.0, 30.0, 5.0)
    xf_in = st.slider("Target xf (ft)", 100, 2000, 500, 50)
    n_samp= st.slider("Dataset Size", 200, 1000, 400, 50)
    st.divider()
    st.caption("Niger Delta · SPE-18247 · PKN/KGD/Radial")

# ── composite parameter dicts ─────────────────────────────────────────────────
UP = {**DEFAULT_RES, **DEFAULT_PERF, **DEFAULT_GEO, **DEFAULT_ECON,
      "permeability_mD":k_in, "k_vertical_mD":k_in*0.10,
      "net_pay_ft":h_in, "initial_pressure_psi":Pi_in,
      "pore_pressure_psi":Pi_in*0.95,
      "spf":float(spf_in), "phasing":float(ph_in),
      "pen_depth_in":pen_in, "underbalance_psi":float(ub_in)}
HF_P = {**DEFAULT_HF, "pump_rate_bpm":qi_in, "target_xf_ft":xf_in,
        "youngs_modulus_psi":UP["youngs_modulus_GPa"]*145038}

# ═════════════════════════════════════════════════════════════════════════════
#  CACHED COMPUTATIONS
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def get_dataset(n):
    from modules.data_gen import NigerDeltaDataGenerator
    return NigerDeltaDataGenerator(n, seed=42).generate()

@st.cache_data(show_spinner=False)
def run_sim_dataset(n):
    from modules.simulator import CoupledSimulator
    return CoupledSimulator().run_dataset(get_dataset(n))

@st.cache_data(show_spinner=False)
def run_single(_p):
    from modules.simulator import CoupledSimulator
    return CoupledSimulator().run_well(dict(_p))

@st.cache_data(show_spinner=False)
def run_hf_design(_hp, _rp):
    from modules.hf_design import HFDesignEngine
    return HFDesignEngine().run(dict(_hp), dict(_rp))

@st.cache_data(show_spinner=False)
def train_ml(n, target):
    from modules.ml_engine import train_all_models
    df = run_sim_dataset(n)
    return train_all_models(df, target=target)

@st.cache_data(show_spinner=False)
def run_nsga(_rp_tuple, pop, gen):
    from modules.optimizer import ObjectiveFunctions, NSGA2, ParetoAnalyzer
    rp = dict(_rp_tuple)
    obj = ObjectiveFunctions(rp)
    nsga= NSGA2(obj.evaluate, list(OPT_BOUNDS.values()),
                pop_size=pop, n_gen=gen, seed=42)
    px_, pf_, pidx = nsga.run()
    pa  = ParetoAnalyzer()
    pfd = pa.decode(pf_[pidx], px_[pidx])
    return pfd, pa.best_balanced(pfd), nsga.history

def kpi(label, val, unit="", color="#2E75B6"):
    st.markdown(
        f'<div class="kpi-card" style="border-left-color:{color}">'
        f'<div class="kpi-title">{label}</div>'
        f'<div class="kpi-val">{val}</div>'
        f'<div class="kpi-unit">{unit}</div></div>', unsafe_allow_html=True)

def section(text):
    st.markdown(f'<div class="sec-hdr">{text}</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  P0 — DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════
if page == PAGES[0]:
    st.markdown(f"<h1 style='color:#2E75B6'>{APP_TITLE}</h1>", unsafe_allow_html=True)
    st.caption(APP_SUB)
    with st.spinner("Simulating selected parameters…"):
        sim  = run_single(tuple(sorted(UP.items())))
        hfr  = run_hf_design(tuple(sorted(HF_P.items())), tuple(sorted(UP.items())))

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Productivity Index", f"{sim['PI_stb_day_psi']:.3f}","STB/d/psi")
    with c2: kpi("Total Skin", f"{sim['S_total']:.2f}","–",
                 "#FF7F0E" if sim["S_total"]>5 else "#28A745")
    with c3: kpi("EUR", f"{sim['EUR_MMbbl']:.2f}","MMbbl","#1B8A8A")
    with c4: kpi("NPV", f"{sim['NPV_MM']:.1f}","M$",
                 "#DC3545" if sim["NPV_MM"]<0 else "#28A745")

    c5,c6,c7,c8 = st.columns(4)
    with c5: kpi("Initial Rate",   f"{sim['q_initial_stbd']:.0f}","STB/day")
    with c6: kpi("HF PI Ratio",    f"{hfr['PI_ratio']:.2f}","× unfractured","#1B8A8A")
    with c7: kpi("Fracture Fcd",   f"{hfr['Fcd']:.2f}","(opt≈1.6)",
                 "#28A745" if 0.5<hfr["Fcd"]<10 else "#FFC107")
    with c8: kpi("Sand Risk",      f"{sim['sand_risk']:.2f}","ratio",
                 "#DC3545" if sim["sand_risk"]>1 else "#28A745")

    st.divider()
    from modules.plots import (plot_2d_ipr, plot_2d_decline,
                                plot_hf_geometry, plot_hf_3d, plot_skin_waterfall)
    cl,cr = st.columns(2)
    with cl: st.plotly_chart(plot_2d_ipr(sim), use_container_width=True)
    with cr: st.plotly_chart(plot_2d_decline(sim), use_container_width=True)
    cl2,cr2 = st.columns(2)
    with cl2: st.plotly_chart(plot_hf_geometry(hfr), use_container_width=True)
    with cr2: st.plotly_chart(plot_hf_3d(hfr), use_container_width=True)
    st.plotly_chart(plot_skin_waterfall(sim), use_container_width=True)
    st.info(f"📌 SPF={spf_in} | φ={ph_in}° | Pen={pen_in} in | UB={ub_in} psi | "
            f"k={k_in} mD | h={h_in} ft | qi={qi_in} bpm | xf={xf_in} ft")


# ═════════════════════════════════════════════════════════════════════════════
#  P1 — DATA HUB
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[1]:
    section("📂 Data Hub — Upload Real-Life Datasets or Use Synthetic Data")
    st.markdown("""
    Upload one or more files in any supported format. The ingestion engine
    auto-parses each format, maps columns to standard property names, and
    prepares the data for simulation and ML modelling.
    """)

    # ── Format badges ─────────────────────────────────────────────────────────
    badges = " ".join(
        f'<span class="fmt-badge">{ext}</span>'
        for ext in SUPPORTED_FORMATS)
    st.markdown(f"**Supported formats:** {badges}", unsafe_allow_html=True)
    st.divider()

    tab_upload, tab_synthetic = st.tabs(["📤 Upload Files", "🔬 Synthetic Generator"])

    # ── Upload tab ────────────────────────────────────────────────────────────
    with tab_upload:
        uploaded = st.file_uploader(
            "Drop files here — multiple files accepted simultaneously",
            accept_multiple_files=True,
            type=[e.lstrip(".") for e in SUPPORTED_FORMATS],
            help="Upload xlsx, xls, csv, las, grdecl, npy, dcm, jpg, png, img, nic, txt, dat")

        if uploaded:
            from modules.file_ingestion import FileIngestionEngine
            engine = FileIngestionEngine()
            bundles = {}

            for f in uploaded:
                with st.expander(f"📄 {f.name}", expanded=True):
                    with st.spinner(f"Parsing {f.name}…"):
                        bundle = engine.ingest(f, f.name)
                    bundles[f.name] = bundle

                    c1, c2 = st.columns([2, 3])
                    with c1:
                        st.markdown("**File Summary**")
                        st.code(bundle.summary())
                        if bundle.warnings:
                            for w in bundle.warnings:
                                st.warning(w)

                    with c2:
                        # Show column mapping controls
                        merged = bundle.all_data()
                        if merged is not None and len(merged) > 0:
                            st.markdown("**Preview (first 5 rows)**")
                            st.dataframe(merged.head(5).round(4),
                                         use_container_width=True)

                            # Column mapper
                            st.markdown("**Column Mapping (optional)**")
                            std_props = ["permeability_mD","porosity","net_pay_ft",
                                         "initial_pressure_psi","oil_viscosity_cp",
                                         "spf","phasing","pen_depth_in",
                                         "q_oil_stbd","BHFP_psi","depth_ft"]
                            col_map = {}
                            raw_cols = list(merged.columns)
                            shown = min(6, len(raw_cols))
                            for i, col in enumerate(raw_cols[:shown]):
                                mapped = st.selectbox(
                                    f"'{col}' →", ["(keep as-is)"] + std_props,
                                    key=f"map_{f.name}_{i}")
                                if mapped != "(keep as-is)":
                                    col_map[col] = mapped

                            if col_map:
                                merged = merged.rename(columns=col_map)
                                bundles[f.name].reservoir = merged
                                st.success(f"Mapped {len(col_map)} column(s)")

                        # Show images if any
                        if bundle.images:
                            from modules.plots import plot_image_analysis
                            st.plotly_chart(
                                plot_image_analysis(bundle.images[0],
                                    f"Image — {f.name}"),
                                use_container_width=True)

                        # Show grid slice if any
                        if bundle.grid and bundle.grid.get("data"):
                            from modules.plots import plot_grid_slice
                            st.plotly_chart(
                                plot_grid_slice(bundle.grid, title=f"Grid — {f.name}"),
                                use_container_width=True)

                        # Show well logs
                        if bundle.well_logs is not None and len(bundle.well_logs) > 0:
                            from modules.plots import plot_log_view
                            st.plotly_chart(
                                plot_log_view(bundle.well_logs,
                                    f"Well Logs — {f.name}"),
                                use_container_width=True)

            st.session_state["bundles"] = bundles
            # Merge all reservoir DataFrames for downstream use
            all_res = [b.all_data() for b in bundles.values()
                       if b.all_data() is not None]
            if all_res:
                merged_all = pd.concat(all_res, ignore_index=True)
                st.session_state["uploaded_df"] = merged_all
                st.success(
                    f"✅ **{len(bundles)} file(s)** ingested — "
                    f"combined dataset: **{len(merged_all)} rows × {merged_all.shape[1]} cols**")
        else:
            st.info("👆 Upload one or more files above to begin real-data analysis.")

    # ── Synthetic tab ─────────────────────────────────────────────────────────
    with tab_synthetic:
        st.markdown("""
        **Niger Delta Synthetic Dataset Generator**
        Generates statistically representative data calibrated to:
        SPE-140437 (SPDC Agbada Fm) · SPE-162990 (ExxonMobil NG) ·
        SPE-196009 (TotalEnergies Ofon) · World Stress Map (West Africa).
        """)
        c1, c2, c3 = st.columns(3)
        n_gen = c1.slider("Samples", 100, 2000, n_samp, 50)
        seed  = c2.number_input("Random Seed", 1, 999, 42)
        incl_geo = c3.checkbox("Include Geomechanics", True)

        if st.button("🔄 Generate Synthetic Dataset", type="primary"):
            from modules.data_gen import NigerDeltaDataGenerator
            with st.spinner(f"Generating {n_gen} synthetic Niger Delta wells…"):
                df_gen = NigerDeltaDataGenerator(n_gen, seed=int(seed)).generate()
            st.session_state["synthetic_df"] = df_gen
            st.success(f"✅ Generated **{len(df_gen)} samples** × **{df_gen.shape[1]} variables**")
            st.dataframe(df_gen.head(10).round(3), use_container_width=True)
            st.download_button("⬇ Download CSV", df_gen.to_csv(index=False),
                               "synthetic_niger_delta.csv", "text/csv")


# ═════════════════════════════════════════════════════════════════════════════
#  P2 — DATA EXPLORER
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[2]:
    section("🔍 Data Explorer & Quality Control")

    # Decide data source
    src = st.radio("Data Source", ["Synthetic Dataset","Uploaded Data"],
                   horizontal=True)
    if src == "Uploaded Data" and "uploaded_df" in st.session_state:
        df_ex = st.session_state["uploaded_df"]
        st.info(f"Using uploaded data: {df_ex.shape[0]} rows × {df_ex.shape[1]} cols")
    else:
        with st.spinner("Loading synthetic dataset…"):
            df_ex = get_dataset(n_samp)
        st.info(f"Using synthetic dataset: {df_ex.shape[0]} rows × {df_ex.shape[1]} cols")

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Dataset","📈 Distributions","🔗 Correlations","📐 Statistics"])

    with tab1:
        st.dataframe(df_ex.round(3), use_container_width=True, height=420)
        st.download_button("⬇ CSV", df_ex.to_csv(index=False), "explorer_data.csv")

    with tab2:
        num_cols = df_ex.select_dtypes("number").columns.tolist()
        c1, c2 = st.columns([1, 3])
        col_sel = c1.selectbox("Variable", num_cols)
        plot_type = c1.radio("Plot type", ["Histogram","Box","Violin"])
        with c2:
            if plot_type == "Histogram":
                fig = px.histogram(df_ex, x=col_sel, nbins=45,
                    template=PLOTLY_THEME, color_discrete_sequence=["#2E75B6"],
                    title=f"Distribution — {col_sel}")
            elif plot_type == "Box":
                fig = px.box(df_ex, y=col_sel, template=PLOTLY_THEME,
                    color_discrete_sequence=["#FF7F0E"],
                    title=f"Box Plot — {col_sel}")
            else:
                fig = px.violin(df_ex, y=col_sel, box=True,
                    template=PLOTLY_THEME, color_discrete_sequence=["#1B8A8A"],
                    title=f"Violin — {col_sel}")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        from modules.plots import plot_2d_heatmap
        st.plotly_chart(plot_2d_heatmap(df_ex), use_container_width=True)

    with tab4:
        st.dataframe(df_ex.describe().T.round(4), use_container_width=True)
        # Missing values
        miss = df_ex.isnull().sum()
        miss = miss[miss>0]
        if len(miss):
            st.warning(f"Missing values detected in {len(miss)} columns:")
            st.dataframe(miss.rename("Missing Count").reset_index(), use_container_width=True)
        else:
            st.success("✅ No missing values detected")


# ═════════════════════════════════════════════════════════════════════════════
#  P3 — PERFORATION SIMULATION
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[3]:
    section("⚙️ Coupled Flow-Geomechanical Simulation Engine")
    st.markdown("""
    **Physics:** Karakas-Tariq (1992) perforation skin · Darcy radial flow + Vogel IPR ·
    Hyperbolic Arps (1945) decline · Biot (1941) poroelasticity ·
    Mohr-Coulomb failure · Damage evolution (Eq 3.17)
    """)

    with st.spinner("Running simulation…"):
        sim_s = run_single(tuple(sorted(UP.items())))
        df_s  = run_sim_dataset(n_samp)

    tab_sw, tab_ds, tab_skin, tab_geo = st.tabs(
        ["Single-Well","Dataset Results","Skin Analysis","Geomechanics"])

    with tab_sw:
        c1,c2,c3,c4 = st.columns(4)
        with c1: kpi("PI",       f"{sim_s['PI_stb_day_psi']:.3f}","STB/d/psi")
        with c2: kpi("S_total",  f"{sim_s['S_total']:.3f}")
        with c3: kpi("EUR",      f"{sim_s['EUR_MMbbl']:.2f}","MMbbl")
        with c4: kpi("NPV",      f"{sim_s['NPV_MM']:.1f}","M$")

        from modules.plots import (plot_2d_ipr, plot_2d_decline,
                                    plot_2d_cumulative, plot_skin_waterfall)
        cl,cr = st.columns(2)
        with cl: st.plotly_chart(plot_2d_ipr(sim_s), use_container_width=True)
        with cr: st.plotly_chart(plot_2d_decline(sim_s), use_container_width=True)
        cl2,cr2 = st.columns(2)
        with cl2: st.plotly_chart(plot_2d_cumulative(sim_s), use_container_width=True)
        with cr2: st.plotly_chart(plot_skin_waterfall(sim_s), use_container_width=True)

        skin_tbl = pd.DataFrame([
            {"Component":"K&T Horizontal (S_H)","Value":round(sim_s["S_H"],4)},
            {"Component":"K&T Vertical (S_V)",  "Value":round(sim_s["S_V"],4)},
            {"Component":"K&T Wellbore (S_wb)", "Value":round(sim_s["S_wb"],4)},
            {"Component":"Formation Damage",     "Value":round(sim_s["S_damage"],4)},
            {"Component":"Non-Darcy",            "Value":round(sim_s["S_nondarcy"],4)},
            {"Component":"TOTAL",                "Value":round(sim_s["S_total"],4)},
        ])
        st.dataframe(skin_tbl, use_container_width=True, hide_index=True)

    with tab_ds:
        disp = ["spf","phasing","pen_depth_in","permeability_mD","net_pay_ft",
                "PI_stb_day_psi","S_total","EUR_MMbbl","NPV_MM","FDI","sand_risk"]
        av = [c for c in disp if c in df_s.columns]
        st.dataframe(df_s[av].round(3), use_container_width=True, height=380)
        c1,c2 = st.columns(2)
        with c1:
            fig_pi = px.histogram(df_s, x="PI_stb_day_psi", nbins=40,
                template=PLOTLY_THEME, color_discrete_sequence=["#2E75B6"],
                title="PI Distribution")
            fig_pi.add_vline(x=BENCHMARKS["PI_stb_day_psi"]["industry_avg"],
                line_dash="dash", line_color="#FF7F0E",
                annotation_text="Industry Avg")
            st.plotly_chart(fig_pi, use_container_width=True)
        with c2:
            fig_sk = px.histogram(df_s, x="S_total", nbins=40,
                template=PLOTLY_THEME, color_discrete_sequence=["#FF7F0E"],
                title="Skin Distribution")
            fig_sk.add_vline(x=BENCHMARKS["skin"]["industry_avg"],
                line_dash="dash", line_color="#DC3545",
                annotation_text="Industry Avg")
            st.plotly_chart(fig_sk, use_container_width=True)

    with tab_skin:
        from modules.plots import plot_2d_skin_vs_spf, plot_2d_pi_vs_pen
        cl,cr = st.columns(2)
        with cl: st.plotly_chart(plot_2d_skin_vs_spf(df_s), use_container_width=True)
        with cr: st.plotly_chart(plot_2d_pi_vs_pen(df_s), use_container_width=True)

    with tab_geo:
        from modules.plots import plot_damage_evolution
        cl,cr = st.columns(2)
        with cl: st.plotly_chart(plot_damage_evolution(), use_container_width=True)
        with cr:
            if "sand_risk" in df_s.columns and "UCS_MPa" in df_s.columns:
                fig_sr = px.scatter(df_s, x="UCS_MPa", y="sand_risk",
                    color="permeability_mD", template=PLOTLY_THEME,
                    title="Sand Risk vs UCS", opacity=0.65)
                fig_sr.add_hline(y=1.0, line_dash="dash", line_color="#DC3545",
                    annotation_text="Risk=1.0 threshold")
                st.plotly_chart(fig_sr, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  P4 — HF DESIGN & DFIT
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[4]:
    section("💧 Hydraulic Fracturing Design, Analysis & DFIT")
    st.markdown("""
    **Models:** PKN (Perkins-Kern-Nordgren 1961/1972) · KGD (Khristianovic-Geertsma-de Klerk 1955/1969) ·
    Radial / Penny-shaped · G-function DFIT (Nolte 1979) · Post-frac PI (Cinco-Ley 1981).
    """)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("**Fracture Model & Treatment**")
        model_sel = st.selectbox("Model", ["PKN","KGD","Radial"])
        qi_hf     = st.number_input("Pump Rate (bpm)", 5.0, 100.0, float(qi_in), 1.0)
        total_fl  = st.number_input("Total Fluid (bbl)", 200.0, 20000.0, 3000.0, 100.0)
        pad_frac  = st.slider("Pad Fraction", 0.10, 0.40, 0.20, 0.05)
    with col_b:
        st.markdown("**Fracture Geometry Targets**")
        xf_hf   = st.number_input("Target xf (ft)", 100, 3000, xf_in, 50)
        Hf_hf   = st.number_input("Fracture Height (ft)", 20, 500, 80, 10)
        CL_val  = st.number_input("Leak-off Coeff CL (ft/√min)", 0.0001, 0.05, 0.002, 0.0005,
                                  format="%.4f")
    with col_c:
        st.markdown("**Proppant Design**")
        prop_mass  = st.number_input("Proppant Mass (klbs)", 50, 2000, 400, 50)
        prop_type  = st.selectbox("Proppant Type",
            ["20/40 Ottawa Sand","20/40 Resin Sand","16/20 Lightweight",
             "20/40 Intermediate ICP","20/40 High-Strength"])
        clos_psi   = st.number_input("Closure Stress (psi)", 1000, 12000, 4200, 100)

    HF_RUN = {**HF_P,
              "model": model_sel, "pump_rate_bpm": qi_hf,
              "total_fluid_bbl": total_fl, "pad_fraction": pad_frac,
              "target_xf_ft": xf_hf, "target_hf_ft": Hf_hf,
              "leakoff_coeff_ft_sqrtmin": CL_val,
              "proppant_mass_klbs": prop_mass, "proppant_type": prop_type,
              "closure_stress_psi": clos_psi,
              "youngs_modulus_psi": UP["youngs_modulus_GPa"]*145038}

    with st.spinner(f"Running {model_sel} HF design…"):
        hfr = run_hf_design(tuple(sorted(HF_RUN.items())), tuple(sorted(UP.items())))

    # ── KPI row ───────────────────────────────────────────────────────────────
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: kpi("xf (ft)",       f"{hfr['xf_ft']:.0f}")
    with c2: kpi("w_max (in)",    f"{hfr['w_max_in']:.3f}")
    with c3: kpi("kf·wf (mD-ft)", f"{hfr['kf_wf_mDft']:.0f}")
    with c4: kpi("Fcd",           f"{hfr['Fcd']:.2f}",
                 "(opt≈1.6)", "#28A745" if 0.5<hfr["Fcd"]<10 else "#FFC107")
    with c5: kpi("PI Ratio",      f"{hfr['PI_ratio']:.2f}","×")
    with c6: kpi("Fluid Eff.",    f"{hfr['fluid_efficiency']*100:.1f}","%")

    tab_geom, tab_3d, tab_sched, tab_dfit, tab_cond, tab_postfrac = st.tabs(
        ["Geometry","3-D Fracture","Pump Schedule","DFIT G-Function",
         "Conductivity","Post-Frac PI"])

    from modules.plots import (plot_hf_geometry, plot_hf_3d,
                                plot_hf_time_evolution, plot_pump_schedule,
                                plot_dfit_gfunction, plot_frac_conductivity_vs_stress,
                                plot_fcd_sensitivity)

    with tab_geom:
        cl,cr = st.columns(2)
        with cl:
            st.plotly_chart(plot_hf_geometry(hfr), use_container_width=True)
        with cr:
            st.plotly_chart(plot_hf_time_evolution(hfr["time_evolution"]),
                            use_container_width=True)
        # Summary table
        st.dataframe(pd.DataFrame([{
            "Parameter":"Model",            "Value":hfr["model"]},
            {"Parameter":"Half-Length xf (ft)",  "Value":f"{hfr['xf_ft']:.1f}"},
            {"Parameter":"Height Hf (ft)",        "Value":f"{hfr['Hf_ft']:.1f}"},
            {"Parameter":"Max Width (in)",         "Value":f"{hfr['w_max_in']:.4f}"},
            {"Parameter":"Avg Width (in)",         "Value":f"{hfr['w_avg_in']:.4f}"},
            {"Parameter":"Net Pressure (psi)",     "Value":f"{hfr['net_pressure_psi']:.1f}"},
            {"Parameter":"Frac Volume (bbl)",      "Value":f"{hfr['V_frac_bbl']:.1f}"},
            {"Parameter":"Fluid Efficiency (%)",   "Value":f"{hfr['fluid_efficiency']*100:.1f}"},
            {"Parameter":"Pump Time (min)",        "Value":f"{hfr['pump_time_min']:.1f}"},
            {"Parameter":"Propped Width (in)",     "Value":f"{hfr['propped_width_in']:.4f}"},
            {"Parameter":"kf (mD)",               "Value":f"{hfr['kf_mD']:.0f}"},
            {"Parameter":"kf·wf (mD-ft)",         "Value":f"{hfr['kf_wf_mDft']:.1f}"},
            {"Parameter":"Fcd",                    "Value":f"{hfr['Fcd']:.3f}"},
            {"Parameter":"PI Unfrac (STB/d/psi)", "Value":f"{hfr['PI_unfrac']:.4f}"},
            {"Parameter":"PI Frac (STB/d/psi)",   "Value":f"{hfr['PI_frac']:.4f}"},
            {"Parameter":"PI Improvement (%)",    "Value":f"{hfr['PI_improvement_pct']:.1f}"},
        ]), use_container_width=True, hide_index=True)

    with tab_3d:
        st.plotly_chart(plot_hf_3d(hfr), use_container_width=True)

    with tab_sched:
        st.plotly_chart(plot_pump_schedule(hfr["schedule_df"]), use_container_width=True)
        st.dataframe(hfr["schedule_df"].round(2), use_container_width=True, hide_index=True)
        st.download_button("⬇ Download Schedule",
            hfr["schedule_df"].to_csv(index=False), "pump_schedule.csv")

    with tab_dfit:
        st.plotly_chart(plot_dfit_gfunction(hfr["dfit_df"]), use_container_width=True)
        cl,cr = st.columns(2)
        with cl:
            st.metric("Closure Stress (psi)", f"{hfr['closure_stress_psi']:.0f}")
            st.metric("ISIP (psi)",            f"{hfr['ISIP_psi']:.0f}")
        with cr:
            st.metric("Net Pressure (psi)",    f"{hfr['net_pressure_psi']:.1f}")
            st.metric("Pump Time (min)",       f"{hfr['pump_time_min']:.1f}")

    with tab_cond:
        from modules.hf_design import ProppantDesign
        all_ptypes = list(ProppantDesign.PROPPANT_DB.keys())
        sel_types  = st.multiselect("Proppant Types to Compare", all_ptypes,
                                     default=all_ptypes[:3])
        if sel_types:
            st.plotly_chart(
                plot_frac_conductivity_vs_stress(sel_types,
                    title="kf·wf vs Closure Stress by Proppant Type"),
                use_container_width=True)

    with tab_postfrac:
        st.plotly_chart(plot_fcd_sensitivity(hfr["xf_table"]),
                        use_container_width=True)
        st.dataframe(hfr["xf_table"].round(3), use_container_width=True, hide_index=True)
        opt = hfr["xf_table"].loc[hfr["xf_table"]["PI_ratio"].idxmax()]
        st.success(f"🎯 **Optimal Design:** xf={opt['xf_ft']:.0f} ft, "
                   f"Fcd={opt['Fcd']:.1f}, PI_ratio={opt['PI_ratio']:.2f}× "
                   f"(+{opt['PI_improvement_pct']:.0f}%)")


# ═════════════════════════════════════════════════════════════════════════════
#  P5 — ML & PINNs
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[5]:
    section("🧠 Physics-Informed ML & Ensemble Modelling")
    tgt = st.selectbox("Prediction Target",
                       ["PI_stb_day_psi","S_total","EUR_MMbbl","NPV_MM"])
    with st.spinner(f"Training PINNs + Ensemble + Kriging for [{tgt}]…"):
        ml = train_ml(n_samp, tgt)

    from modules.plots import (plot_training_history, plot_predicted_vs_actual,
                                plot_feature_importance, plot_sobol_indices)
    from modules.analysis import ResultsTabulator

    tab_pinn, tab_ens, tab_krig, tab_sens, tab_cmp = st.tabs(
        ["PINNs","Ensemble RF+GB","Kriging (GPR)","Sobol Sensitivity","Model Comparison"])

    with tab_pinn:
        m = ml["pinn"]["metrics"]
        c1,c2,c3 = st.columns(3)
        with c1: kpi("R²",   f"{m['R2']:.4f}", color="#28A745" if m["R2"]>0.85 else "#FFC107")
        with c2: kpi("RMSE", f"{m['RMSE']:.4f}")
        with c3: kpi("MAPE", f"{m['MAPE']:.2f}", "%")
        if ml["pinn"].get("history",{}).get("epoch"):
            st.plotly_chart(plot_training_history(ml["pinn"]["history"]),
                            use_container_width=True)
        yte = ml["pinn"]["yte"]
        yp  = ml["pinn"]["model"].predict(ml["pinn"]["Xte"])
        st.plotly_chart(plot_predicted_vs_actual(yte, yp, "PINNs", tgt),
                        use_container_width=True)

    with tab_ens:
        m = ml["ensemble"]["metrics"]
        c1,c2,c3,c4 = st.columns(4)
        with c1: kpi("R²",    f"{m['R2']:.4f}", color="#28A745" if m["R2"]>0.90 else "#FFC107")
        with c2: kpi("RMSE",  f"{m['RMSE']:.4f}")
        with c3: kpi("MAPE",  f"{m['MAPE']:.2f}", "%")
        with c4: kpi("CV R²", f"{m.get('cv_R2',0):.4f}")
        yte  = ml["ensemble"]["yte"]
        yens = ml["ensemble"]["model"].predict(ml["ensemble"]["Xte"])
        ymn, ysd = ml["ensemble"]["model"].predict_uncertainty(ml["ensemble"]["Xte"])
        cl,cr = st.columns(2)
        with cl: st.plotly_chart(plot_predicted_vs_actual(yte, yens, "Ensemble", tgt),
                                  use_container_width=True)
        with cr:
            idx = np.argsort(yte)[:80]
            fig_u = go.Figure()
            fig_u.add_trace(go.Scatter(x=list(range(80)), y=yte[idx],
                mode="markers", name="Actual", marker=dict(color="#2E75B6",size=5)))
            fig_u.add_trace(go.Scatter(x=list(range(80)), y=ymn[idx],
                mode="lines", name="Predicted", line=dict(color="#FF7F0E")))
            fig_u.add_traces([
                go.Scatter(x=list(range(80)), y=ymn[idx]+2*ysd[idx],
                    mode="lines", line=dict(width=0), showlegend=False),
                go.Scatter(x=list(range(80)), y=ymn[idx]-2*ysd[idx],
                    mode="lines", fill="tonexty",
                    fillcolor="rgba(255,127,14,0.15)",
                    line=dict(width=0), name="±2σ")])
            fig_u.update_layout(template=PLOTLY_THEME,
                title="Ensemble ±2σ Uncertainty Band",
                xaxis_title="Sorted Sample Index", height=400)
            st.plotly_chart(fig_u, use_container_width=True)
        st.plotly_chart(plot_feature_importance(ml["feature_importance"]),
                        use_container_width=True)

    with tab_krig:
        m = ml["kriging"]["metrics"]
        c1,c2,c3,c4 = st.columns(4)
        with c1: kpi("R²",      f"{m['R2']:.4f}")
        with c2: kpi("RMSE",    f"{m['RMSE']:.4f}")
        with c3: kpi("MAPE",    f"{m['MAPE']:.2f}","%")
        with c4: kpi("Mean σ",  f"{m.get('mean_std',0):.4f}","(UQ)")
        yte   = ml["kriging"]["yte"]
        ykrig = ml["kriging"]["model"].predict(ml["kriging"]["Xte"])
        ykstd = ml["kriging"]["model"].predict_std(ml["kriging"]["Xte"])[1]
        cl,cr = st.columns(2)
        with cl: st.plotly_chart(plot_predicted_vs_actual(yte, ykrig, "Kriging", tgt),
                                  use_container_width=True)
        with cr:
            fig_s = px.histogram(ykstd, nbins=40, template=PLOTLY_THEME,
                title="GPR Prediction σ Distribution",
                labels={"value":"σ"}, color_discrete_sequence=["#1B8A8A"])
            st.plotly_chart(fig_s, use_container_width=True)

    with tab_sens:
        from modules.ml_engine import SensitivityAnalyzer, FEATURE_COLS
        df_sa = run_sim_dataset(n_samp)
        fn    = [f for f in FEATURE_COLS if f in df_sa.columns][:6]
        bds   = [(float(df_sa[f].min()), float(df_sa[f].max())) for f in fn]

        # The ensemble model was trained on ALL of FEATURE_COLS (8 features), but
        # the Sobol sweep above intentionally varies only the first 6 (for a
        # readable plot). Any features left out of the sweep must be held fixed
        # at a representative value (median) and re-attached, in the model's
        # original training column order, before calling predict() — otherwise
        # the StandardScaler raises "X has 6 features, but ... expecting 8".
        fixed_cols = [f for f in FEATURE_COLS if f not in fn]
        fixed_vals = {f: float(df_sa[f].median()) for f in fixed_cols}

        def _fn(X):
            Xdf = pd.DataFrame(X, columns=fn)
            for f in fixed_cols:
                Xdf[f] = fixed_vals[f]
            Xdf = Xdf[FEATURE_COLS]  # reorder to match training feature order
            return ml["ensemble"]["model"].predict(Xdf.values)

        sa = SensitivityAnalyzer(_fn, len(fn), fn, N=300)
        with st.spinner("Computing Sobol indices…"):
            sdf = sa.compute(bds)
        st.plotly_chart(plot_sobol_indices(sdf), use_container_width=True)
        st.dataframe(ResultsTabulator().sensitivity_summary(sdf),
                     use_container_width=True, hide_index=True)

    with tab_cmp:
        tbl = ResultsTabulator().model_comparison_table(ml, tgt)
        st.dataframe(tbl, use_container_width=True, hide_index=True)
        fig_c = go.Figure()
        for i, row in tbl.iterrows():
            fig_c.add_trace(go.Bar(name=row["Model"],x=[row["Model"]],y=[row["R²"]],
                marker_color=["#2E75B6","#FF7F0E","#28A745"][i%3]))
        fig_c.add_hline(y=BENCHMARKS["ML_R2"]["target"], line_dash="dash",
            line_color="red", annotation_text="Target R²=0.95")
        fig_c.update_layout(template=PLOTLY_THEME, title="Model R² Comparison",
            yaxis_range=[0,1.1], height=380)
        st.plotly_chart(fig_c, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  P6 — NSGA-II OPTIMIZATION
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[6]:
    section("🎯 NSGA-II Multi-Objective Optimization")
    st.markdown("""
    **8 Objectives:** ↑ PI · ↑ EUR · ↑ NPV · ↑ SRV · ↓ Skin · ↓ Cost · ↓ FDI · ↓ Sand Risk  
    **Decision Variables:** SPF · Pen. Depth · Phasing · Hole Dia. · Underbalance · Cluster Spacing · No. Clusters
    """)
    c1,c2,c3 = st.columns(3)
    pop = c1.slider("Population", 30, 120, 50, 10)
    gen = c2.slider("Generations", 15, 80,  35, 5)
    c3.info(f"≈{pop*gen*8:,} objective evaluations")

    rp_key = tuple(sorted({**DEFAULT_RES,**DEFAULT_GEO,
        "permeability_mD":k_in,"net_pay_ft":h_in,
        "initial_pressure_psi":Pi_in}.items()))

    if st.button("▶️ Run NSGA-II", type="primary"):
        with st.spinner(f"NSGA-II: {gen} generations × {pop} individuals…"):
            pfd, best, hist = run_nsga(rp_key, pop, gen)
        st.session_state.update({"pfd":pfd,"best":best,"nsga_hist":hist})

    if "pfd" not in st.session_state:
        st.info("👆 Click **Run NSGA-II** to start"); st.stop()

    pfd  = st.session_state["pfd"]
    best = st.session_state["best"]
    hist = st.session_state["nsga_hist"]

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Pareto Solutions", len(pfd))
    with c2: kpi("Best PI", f"{pfd['PI (STB/d/psi)'].max():.3f}","STB/d/psi")
    with c3: kpi("Best NPV", f"{pfd['NPV (M$)'].max():.1f}","M$")
    with c4: kpi("Min Skin", f"{pfd['Skin S_total'].min():.2f}")

    from modules.plots import plot_pareto_2d, plot_pareto_3d
    tab_2d,tab_3d,tab_conv,tab_sol,tab_tbl = st.tabs(
        ["Pareto 2-D","Pareto 3-D","Convergence","Best Solution","Table"])

    with tab_2d:
        obj_cols = [c for c in pfd.columns if "(" in c]
        if len(obj_cols) >= 2:
            x_c = st.selectbox("X", obj_cols, 0)
            y_c = st.selectbox("Y", obj_cols, 2)
            st.plotly_chart(plot_pareto_2d(pfd,x_c,y_c), use_container_width=True)

    with tab_3d:
        st.plotly_chart(plot_pareto_3d(pfd), use_container_width=True)

    with tab_conv:
        fg = go.Figure(go.Scatter(x=hist["gen"], y=hist["hypervolume"],
            mode="lines+markers", line=dict(color="#2E75B6")))
        fg.update_layout(template=PLOTLY_THEME,
            title="Hypervolume Convergence", height=380,
            xaxis_title="Generation", yaxis_title="Hypervolume")
        st.plotly_chart(fg, use_container_width=True)

    with tab_sol:
        if best is not None:
            cols_obj = [c for c in pfd.columns if "(" in c]
            cols_var = ["SPF","Pen_in","Phasing","Hole_in","UB_psi","CS_ft","N_clust"]
            cl,cr = st.columns(2)
            with cl:
                st.markdown("**Objective Values — Balanced Solution**")
                for c_ in cols_obj:
                    if c_ in best.index: st.metric(c_, f"{best[c_]:.3f}")
            with cr:
                st.markdown("**Optimal Design Variables**")
                vmap={"SPF":"Shot Density","Pen_in":"Pen. Depth (in)",
                      "Phasing":"Phasing (°)","Hole_in":"Hole Dia (in)",
                      "UB_psi":"Underbalance (psi)","CS_ft":"Cluster Spacing (ft)",
                      "N_clust":"No. Clusters"}
                for dv,lbl in vmap.items():
                    if dv in best.index: st.metric(lbl, f"{best[dv]:.2f}")

    with tab_tbl:
        st.dataframe(pfd.round(3), use_container_width=True, height=380)
        st.download_button("⬇ Pareto CSV", pfd.to_csv(index=False),
                           "pareto_front.csv","text/csv")


# ═════════════════════════════════════════════════════════════════════════════
#  P7 — 2D–9D VISUALIZATION HUB
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[7]:
    section("🌐 Multi-Dimensional Visualization Hub (2D – 9D)")
    st.markdown("Each tab adds one extra encoding dimension. Interact with all plots.")
    with st.spinner("Loading dataset…"):
        df_v = run_sim_dataset(n_samp)
    sim_v = run_single(tuple(sorted(UP.items())))

    from modules.plots import (
        plot_2d_ipr, plot_2d_decline, plot_2d_skin_vs_spf, plot_2d_pi_vs_pen,
        plot_2d_heatmap, plot_3d_surface, plot_3d_scatter,
        plot_4d_scatter, plot_5d_scatter, plot_6d_scatter,
        plot_7d_animated, plot_8d_faceted, plot_9d_parallel, plot_9d_splom)

    tabs = st.tabs(["2-D","3-D","4-D","5-D","6-D","7-D","8-D","9-D Parallel","9-D SPLOM"])

    with tabs[0]:
        st.caption("**Dim 1 + Dim 2.** Standard x-y plots.")
        c1,c2 = st.columns(2)
        with c1: st.plotly_chart(plot_2d_skin_vs_spf(df_v), use_container_width=True)
        with c2: st.plotly_chart(plot_2d_pi_vs_pen(df_v),    use_container_width=True)
        c3,c4 = st.columns(2)
        with c3: st.plotly_chart(plot_2d_heatmap(df_v),     use_container_width=True)
        with c4: st.plotly_chart(plot_2d_ipr(sim_v),        use_container_width=True)

    with tabs[1]:
        st.caption("**Dims 1-2-3.** x + y + z axes.")
        c1,c2 = st.columns(2)
        with c1: st.plotly_chart(plot_3d_surface(df_v), use_container_width=True)
        with c2: st.plotly_chart(plot_3d_scatter(df_v), use_container_width=True)

    with tabs[2]:
        st.caption("**Dim 4 = Colour.** SPF × Pen × Phasing coloured by PI.")
        st.plotly_chart(plot_4d_scatter(df_v), use_container_width=True)

    with tabs[3]:
        st.caption("**Dim 5 = Marker Size.** k × h × Pᵢ · colour=PI · size=EUR.")
        st.plotly_chart(plot_5d_scatter(df_v), use_container_width=True)

    with tabs[4]:
        st.caption("**Dim 6 = Marker Symbol.** SPF × Pen × k · colour=PI · size=EUR · symbol=Phasing.")
        st.plotly_chart(plot_6d_scatter(df_v), use_container_width=True)

    with tabs[5]:
        st.caption("**Dim 7 = Animation Slider.** Underbalance band. Press ▶ Play.")
        st.plotly_chart(plot_7d_animated(df_v), use_container_width=True)

    with tabs[6]:
        st.caption("**Dims 7-8 = Row & Column Facets.** k-band (rows) × Phasing-band (cols).")
        st.plotly_chart(plot_8d_faceted(df_v), use_container_width=True)

    with tabs[7]:
        st.caption("**9 axes:** SPF · Pen · Phasing · k · h · Pᵢ · UCS · Skin · PI | **Colour = NPV**")
        st.markdown("""
        | Axis | Variable | Unit |
        |------|----------|------|
        | 1 | SPF | shots/ft |
        | 2 | Pen. Depth | in |
        | 3 | Phasing | ° |
        | 4 | Permeability k | mD |
        | 5 | Net Pay h | ft |
        | 6 | Initial Pressure Pᵢ | psi |
        | 7 | UCS | MPa |
        | 8 | Skin S | — |
        | 9 | PI | STB/d/psi |
        """)
        st.plotly_chart(plot_9d_parallel(df_v), use_container_width=True)
        st.caption("💡 Drag axis handles to filter design corridors.")

    with tabs[8]:
        st.caption("**9-D Scatter Plot Matrix (SPLOM)** — all pairwise relationships.")
        st.plotly_chart(plot_9d_splom(df_v), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  P8 — PERFORMANCE METRICS
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[8]:
    section("📈 Performance Metrics & KPI Evaluation")
    with st.spinner("Computing metrics…"):
        df_m = run_sim_dataset(n_samp)
    from modules.analysis import PerformanceMetrics, ResultsTabulator
    pm = PerformanceMetrics(); rt = ResultsTabulator()

    tab_kpi, tab_top, tab_ml, tab_exp = st.tabs(
        ["KPI Summary","Top Designs","ML Accuracy","Export"])

    with tab_kpi:
        tbl = pm.summary_table(df_m)
        st.dataframe(tbl, use_container_width=True, hide_index=True)
        kpi_sel = st.multiselect("Violin variables",
            ["PI_stb_day_psi","S_total","EUR_MMbbl","NPV_MM","FDI","sand_risk"],
            default=["PI_stb_day_psi","S_total","EUR_MMbbl"])
        if kpi_sel:
            fig_v = make_subplots(rows=1, cols=len(kpi_sel),
                                  subplot_titles=kpi_sel)
            for i, col in enumerate(kpi_sel):
                if col in df_m.columns:
                    fig_v.add_trace(go.Violin(y=df_m[col], name=col,
                        box_visible=True, meanline_visible=True,
                        fillcolor="rgba(46,117,182,0.35)",
                        line_color="#2E75B6"), row=1, col=i+1)
            fig_v.update_layout(template=PLOTLY_THEME, height=440, showlegend=False)
            st.plotly_chart(fig_v, use_container_width=True)

    with tab_top:
        best_tbl = rt.best_designs_table(df_m, 15)
        st.dataframe(best_tbl.round(3), use_container_width=True, hide_index=True)
        fig_sm = px.scatter_matrix(best_tbl.head(15),
            dimensions=["spf","pen_depth_in","PI_stb_day_psi","NPV_MM","S_total"],
            color="Composite Score", color_continuous_scale="Plasma",
            template=PLOTLY_THEME, title="Top-15 Designs Scatter Matrix")
        fig_sm.update_traces(diagonal_visible=False, marker=dict(size=5))
        st.plotly_chart(fig_sm, use_container_width=True)

    with tab_ml:
        tgt_m = st.selectbox("Target", ["PI_stb_day_psi","S_total","EUR_MMbbl"],
                             key="met_tgt")
        ml_m  = train_ml(n_samp, tgt_m)
        tbl_ml= rt.model_comparison_table(ml_m, tgt_m)
        st.dataframe(tbl_ml, use_container_width=True, hide_index=True)

    with tab_exp:
        exp_df = rt.full_results_export(df_m)
        st.dataframe(exp_df.head(20), use_container_width=True)
        st.download_button("⬇ CSV", exp_df.to_csv(index=False),
                           "perfosim_results.csv","text/csv")
        try:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as w:
                exp_df.to_excel(w, sheet_name="Results", index=False)
                pm.summary_table(df_m).to_excel(w, sheet_name="KPIs", index=False)
            st.download_button("⬇ Excel", buf.getvalue(),
                "perfosim_results.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception:
            pass


# ═════════════════════════════════════════════════════════════════════════════
#  P9 — BENCHMARK COMPARISON
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[9]:
    section("🏆 Industry Benchmark & Literature Comparison")
    with st.spinner("Loading…"):
        df_b   = run_sim_dataset(n_samp)
        hf_res = run_hf_design(tuple(sorted(HF_P.items())), tuple(sorted(UP.items())))
    from modules.analysis import BenchmarkComparator
    from modules.plots import plot_benchmark_bar, plot_radar_benchmark
    bc = BenchmarkComparator()

    tab_pi, tab_skin, tab_hf, tab_radar, tab_lit = st.tabs(
        ["PI Benchmark","Skin Benchmark","HF Benchmark","Radar","Literature"])

    with tab_pi:
        sv = float(df_b["PI_stb_day_psi"].mean())
        st.metric("Study Mean PI", f"{sv:.3f} STB/d/psi")
        st.dataframe(bc.compare_scalar(sv,"PI_stb_day_psi"),
                     use_container_width=True, hide_index=True)
        bd = {k:v for k,v in BENCHMARKS["PI_stb_day_psi"].items() if k!="source"}
        st.plotly_chart(plot_benchmark_bar(sv, bd, "PI (STB/d/psi)",
            "PI Benchmark"), use_container_width=True)

    with tab_skin:
        sv_s = float(df_b["S_total"].mean())
        st.metric("Study Mean Skin", f"{sv_s:.2f}")
        st.dataframe(bc.compare_scalar(sv_s,"skin"),
                     use_container_width=True, hide_index=True)
        bd_s = {k:v for k,v in BENCHMARKS["skin"].items() if k!="source"}
        st.plotly_chart(plot_benchmark_bar(sv_s, bd_s, "Skin Factor",
            "Skin Benchmark"), use_container_width=True)
        si = bc.skin_improvement_summary(df_b)
        if len(si): st.dataframe(si.head(20), use_container_width=True, hide_index=True)

    with tab_hf:
        Fcd_val    = float(hf_res["Fcd"])
        pi_rat_val = float(hf_res["PI_ratio"])
        c1,c2 = st.columns(2)
        with c1:
            bd_fcd = {k:v for k,v in BENCHMARKS["Fcd"].items() if k!="source"}
            st.plotly_chart(plot_benchmark_bar(Fcd_val, bd_fcd, "Fcd",
                "Dimensionless Conductivity Benchmark"), use_container_width=True)
        with c2:
            bd_pr = {k:v for k,v in BENCHMARKS["PI_frac_mult"].items() if k!="source"}
            st.plotly_chart(plot_benchmark_bar(pi_rat_val, bd_pr, "PI Ratio",
                "Post-Frac PI Ratio Benchmark"), use_container_width=True)

    with tab_radar:
        cats = ["PI","EUR","NPV","Recovery\nFactor","1-Skin","1-FDI"]
        hi   = [8, 20, 50, 0.6, 1, 1]
        sv_r = [float(df_b["PI_stb_day_psi"].mean()),
                float(df_b["EUR_MMbbl"].mean()),
                float(df_b["NPV_MM"].mean()),
                float(df_b["recovery_factor"].mean()),
                1 - float(df_b["S_total"].clip(0).mean())/20,
                1 - float(df_b["FDI"].mean())]
        bv_r = [BENCHMARKS["PI_stb_day_psi"]["industry_avg"],
                BENCHMARKS["EUR_MMbbl"]["median"],
                BENCHMARKS["NPV_MM"]["median"],
                BENCHMARKS["recovery_factor"]["primary"],
                1 - BENCHMARKS["skin"]["industry_avg"]/20,
                1 - BENCHMARKS["FDI"]["acceptable"]]
        norm = lambda v,h: max(0, min(1, v/max(h,1e-9)))
        svn  = [norm(v,h) for v,h in zip(sv_r,hi)]
        bvn  = [norm(v,h) for v,h in zip(bv_r,hi)]
        st.plotly_chart(plot_radar_benchmark(cats, svn, bvn,
            "Normalised Performance Radar"), use_container_width=True)

    with tab_lit:
        lit_df = bc.literature_table()
        st.dataframe(lit_df, use_container_width=True, hide_index=True)
        fig_l = go.Figure()
        for _, row in lit_df.iterrows():
            if pd.notna(row.get("PI Improvement (%)")):
                clr = "#DC3545" if "This Study" in str(row["Study / Authors"]) else "#2E75B6"
                fig_l.add_trace(go.Bar(name=row["Study / Authors"],
                    x=[row["Study / Authors"]],
                    y=[row["PI Improvement (%)"]],
                    marker_color=clr,
                    text=[f"{row['PI Improvement (%)']:.0f}%"],
                    textposition="outside"))
        fig_l.update_layout(template=PLOTLY_THEME, showlegend=False,
            title="PI Improvement (%) by Published Study", height=440,
            xaxis_tickangle=-25, yaxis_title="PI Improvement (%)")
        st.plotly_chart(fig_l, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  P10 — RESULTS ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
elif page == PAGES[10]:
    section("🔬 Comprehensive Results Analysis")
    with st.spinner("Building analysis…"):
        df_a = run_sim_dataset(n_samp)

    tab_stat, tab_perf, tab_corr, tab_cont, tab_geo = st.tabs(
        ["Statistics","Performance Deep-Dive","Correlations","Contour Maps","Geo Risk"])

    with tab_stat:
        st.dataframe(df_a.describe().T.round(4), use_container_width=True)
        col_out = st.selectbox("Outlier Detection — Variable",
                               df_a.select_dtypes("number").columns.tolist())
        v = df_a[col_out].dropna()
        Q1,Q3 = v.quantile(0.25), v.quantile(0.75); IQR = Q3-Q1
        n_out = int(((v<Q1-1.5*IQR)|(v>Q3+1.5*IQR)).sum())
        fig_bx = px.box(df_a, y=col_out, template=PLOTLY_THEME,
            title=f"{col_out} — {n_out} outliers")
        st.plotly_chart(fig_bx, use_container_width=True)
        st.info(f"**{n_out}** outliers | Q1={Q1:.3f} Q3={Q3:.3f} IQR={IQR:.3f}")

    with tab_perf:
        df_a2 = df_a.copy()
        df_a2["SPF_cat"] = df_a2["spf"].apply(
            lambda v: "Low(4-8)" if v<=8 else ("Mid(12)" if v==12 else "High(16-20)"))
        df_a2["k_cat"]   = pd.qcut(df_a2["permeability_mD"],3,labels=["Low-k","Mid-k","High-k"])
        c1,c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.box(df_a2, x="SPF_cat", y="PI_stb_day_psi",
                color="SPF_cat", template=PLOTLY_THEME,
                title="PI by SPF Category"), use_container_width=True)
        with c2:
            st.plotly_chart(px.box(df_a2, x="phasing", y="PI_stb_day_psi",
                color="phasing", template=PLOTLY_THEME,
                title="PI by Phasing",
                category_orders={"phasing":[60,90,120,135,180]}),
                use_container_width=True)
        st.plotly_chart(px.scatter(df_a2, x="EUR_MMbbl", y="NPV_MM",
            color="PI_stb_day_psi", size="completion_cost_MM",
            opacity=0.65, template=PLOTLY_THEME,
            color_continuous_scale="Plasma",
            title="EUR vs NPV (size=Cost, colour=PI)"), use_container_width=True)

    with tab_corr:
        if "PI_stb_day_psi" in df_a.columns:
            num_c = df_a.select_dtypes("number").columns.tolist()
            cs = df_a[num_c].corrwith(df_a["PI_stb_day_psi"],
                                       method="spearman").dropna()
            cs = cs.drop("PI_stb_day_psi", errors="ignore").sort_values()
            fig_co = go.Figure(go.Bar(x=cs.values, y=cs.index, orientation="h",
                marker=dict(color=cs.values, colorscale="RdBu", cmid=0,
                            line=dict(width=0))))
            fig_co.update_layout(template=PLOTLY_THEME,
                title="Spearman ρ with PI", height=600,
                yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_co, use_container_width=True)

    with tab_cont:
        from scipy.interpolate import griddata
        x = df_a["spf"].values; y = df_a["pen_depth_in"].values
        z = df_a["PI_stb_day_psi"].values
        xi = np.linspace(x.min(),x.max(),50); yi = np.linspace(y.min(),y.max(),50)
        XI,YI = np.meshgrid(xi,yi)
        ZI = griddata((x,y), z, (XI,YI), method="linear")
        fig_ct = go.Figure(go.Contour(x=xi, y=yi, z=ZI,
            colorscale="Plasma", colorbar=dict(title="PI"),
            contours=dict(showlabels=True, labelfont=dict(color="white"))))
        fig_ct.update_layout(template=PLOTLY_THEME,
            title="PI Contour: SPF × Penetration Depth",
            xaxis_title="SPF", yaxis_title="Pen. Depth (in)", height=480)
        st.plotly_chart(fig_ct, use_container_width=True)

    with tab_geo:
        c1,c2 = st.columns(2)
        with c1:
            if "sand_risk" in df_a.columns:
                fig_rm = px.scatter(df_a, x="sand_risk", y="damage_index",
                    color=df_a["sand_risk"].apply(
                        lambda v: "High" if v>1.5 else ("Medium" if v>0.8 else "Low")),
                    template=PLOTLY_THEME,
                    color_discrete_map={"Low":"#28A745","Medium":"#FFC107","High":"#DC3545"},
                    title="Geomechanical Risk Matrix", opacity=0.70)
                fig_rm.add_vline(x=1.0, line_dash="dash", line_color="#DC3545")
                st.plotly_chart(fig_rm, use_container_width=True)
        with c2:
            if "damage_index" in df_a.columns:
                fig_di = px.histogram(df_a, x="damage_index", nbins=40,
                    color_discrete_sequence=["#FF7F0E"], template=PLOTLY_THEME,
                    title="Damage Index Distribution")
                fig_di.add_vline(x=0.75, line_dash="dot", line_color="#DC3545",
                    annotation_text="D_crit=0.75")
                st.plotly_chart(fig_di, use_container_width=True)

    st.success("✅ Full analysis complete. Download results via 📈 Performance Metrics → Export.")
