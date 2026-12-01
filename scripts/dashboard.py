"""
KarachiFlow — Microscopic Traffic Simulation & Parallel HPC Dashboard
=====================================================================
Interactive single-page GIS telemetry and parallel computing analytics application
for microscopic traffic simulation replay, congestion shockwave analysis, and
multi-paradigm HPC scaling evaluation across OpenMP, MS-MPI, Hybrid, and CUDA.
"""

import os
import glob
import json
import time
import threading
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk

import visualizer
import metrics_plotter

st.set_page_config(
    page_title="KarachiFlow — Urban Traffic & HPC Simulator",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Unified Dark Slate Design System (High-Contrast WCAG AA+, Rem Typography)
st.markdown(
    """
    <style>
    /* 1. Global Canvas & Chrome Removal */
    .stApp {
        background: radial-gradient(ellipse at 50% -10%, #111c33 0%, #070b14 65%, #05080f 100%) !important;
        color: #f1f5f9 !important;
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        line-height: 1.45;
    }

    [data-testid="stSidebar"],
    section[data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    header[data-testid="stHeader"],
    footer,
    .stDeployButton,
    [data-testid="stToolbar"] {
        display: none !important;
    }

    .block-container {
        padding: 1rem 2rem 1.75rem 2rem !important;
        max-width: 100% !important;
    }

    /* 2. Top Brand Header Bar */
    .top-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 24, 39, 0.85) 100%);
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 0.875rem;
        padding: 0.9rem 1.35rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(16px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
    }
    .nav-brand {
        display: flex;
        align-items: center;
    }
    .brand-text-group {
        display: flex;
        flex-direction: column;
        border-left: 3px solid #38bdf8;
        padding-left: 0.95rem;
    }
    .brand-title {
        font-size: clamp(1.85rem, 1.45rem + 1vw, 2.4rem);
        font-weight: 800;
        letter-spacing: -0.035em;
        line-height: 1.08;
        background: linear-gradient(90deg, #ffffff 0%, #bae6fd 55%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .brand-subtitle {
        font-size: 0.86rem;
        font-weight: 500;
        color: #94a3b8;
        letter-spacing: 0.015em;
        margin-top: 0.2rem;
    }
    .nav-meta {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.65rem;
    }
    .meta-pill {
        display: inline-flex;
        align-items: center;
        padding: 0.35rem 0.75rem;
        border-radius: 0.5rem;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(30, 41, 59, 0.8);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.2);
        font-family: "JetBrains Mono", Consolas, monospace;
    }
    .step-pill {
        display: inline-flex;
        align-items: center;
        padding: 0.35rem 0.8rem;
        border-radius: 0.5rem;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.32);
        font-family: "JetBrains Mono", Consolas, monospace;
    }

    /* 3. High-Contrast KPI Metric Cards */
    div[data-testid="metric-container"],
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.84) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 0.75rem !important;
        padding: 0.9rem 1.1rem !important;
        backdrop-filter: blur(16px) !important;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.32) !important;
        transition: transform 0.18s ease, border-color 0.18s ease !important;
    }
    div[data-testid="metric-container"]:hover,
    div[data-testid="stMetric"]:hover {
        border-color: rgba(56, 189, 248, 0.4) !important;
        transform: translateY(-2px) !important;
    }
    [data-testid="metric-container"] label,
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] div,
    [data-testid="stMetricLabel"] span {
        color: #cbd5e1 !important;
        opacity: 1 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
        line-height: 1.3 !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div {
        color: #f8fafc !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        font-family: "JetBrains Mono", Consolas, monospace !important;
        letter-spacing: -0.02em !important;
        line-height: 1.25 !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricDelta"],
    div[data-testid="stMetricDelta"],
    div[data-testid="stMetricDelta"] div {
        background: transparent !important;
        font-size: 0.76rem !important;
        font-weight: 500 !important;
        font-family: "JetBrains Mono", Consolas, monospace !important;
        color: #7dd3fc !important;
        opacity: 1 !important;
    }
    div[data-testid="stMetricDelta"] svg {
        display: none !important;
    }

    /* 4. Segmented Tab Bar */
    div[data-testid="stTabs"] {
        margin-top: 0.45rem;
        margin-bottom: 0.75rem;
    }
    div[data-testid="stTabs"] [role="tablist"] {
        background: rgba(15, 23, 42, 0.85) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 0.75rem !important;
        padding: 0.3rem 0.4rem !important;
        gap: 0.4rem !important;
    }
    div[data-testid="stTabs"] [role="tab"] {
        border-radius: 0.5rem !important;
        padding: 0.5rem 1.2rem !important;
        color: #94a3b8 !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        border: none !important;
        transition: all 0.18s ease !important;
    }
    div[data-testid="stTabs"] [role="tab"]:hover {
        color: #e2e8f0 !important;
        background: rgba(30, 41, 59, 0.65) !important;
    }
    div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background: rgba(56, 189, 248, 0.16) !important;
        color: #7dd3fc !important;
        box-shadow: 0 2px 10px rgba(56, 189, 248, 0.18) !important;
    }

    /* 5. Dark Selectboxes, Dropdown Popovers & Sliders */
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p {
        color: #cbd5e1 !important;
        opacity: 1 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
    }
    [data-baseweb="select"] > div {
        background-color: #111827 !important;
        border: 1px solid rgba(148, 163, 184, 0.28) !important;
        color: #f1f5f9 !important;
        border-radius: 0.55rem !important;
        min-height: 2.55rem !important;
    }
    [data-baseweb="select"] > div:hover {
        border-color: rgba(56, 189, 248, 0.55) !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    [data-baseweb="select"] input {
        color: #f1f5f9 !important;
        background-color: transparent !important;
    }
    [data-baseweb="select"] svg {
        fill: #94a3b8 !important;
        color: #94a3b8 !important;
    }
    div[data-baseweb="popover"],
    ul[data-baseweb="menu"],
    div[data-baseweb="menu"] {
        background-color: #0f172a !important;
        border: 1px solid rgba(56, 189, 248, 0.25) !important;
        border-radius: 0.55rem !important;
    }
    li[role="option"] {
        background-color: #0f172a !important;
        color: #e2e8f0 !important;
    }
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {
        background-color: rgba(56, 189, 248, 0.18) !important;
        color: #7dd3fc !important;
    }

    /* 6. Transport Control Dock & Legend */
    .control-dock {
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 0.75rem;
        padding: 0.75rem 1.15rem;
        margin-top: 0.6rem;
        margin-bottom: 0.75rem;
        backdrop-filter: blur(16px);
    }
    .dock-header-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .dock-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #cbd5e1;
        margin: 0;
    }
    .compact-legend {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        font-size: 0.76rem;
        font-family: "JetBrains Mono", Consolas, monospace;
    }
    .legend-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        color: #e2e8f0;
    }
    .dot-green    { width: 0.55rem; height: 0.55rem; border-radius: 50%; background: #00e676; }
    .dot-amber    { width: 0.55rem; height: 0.55rem; border-radius: 50%; background: #ffd600; }
    .dot-red      { width: 0.55rem; height: 0.55rem; border-radius: 50%; background: #ff1744; }
    .dot-deadlock { width: 0.55rem; height: 0.55rem; border-radius: 50%; background: #ff0080; }

    /* 7. Buttons, Toggles, Expanders & Focus Cards */
    div.stButton > button {
        border-radius: 0.55rem !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
        background: #111827 !important;
        color: #f1f5f9 !important;
        transition: all 0.15s ease !important;
    }
    div.stButton > button:hover {
        background: rgba(56, 189, 248, 0.18) !important;
        border-color: rgba(56, 189, 248, 0.5) !important;
        color: #7dd3fc !important;
    }
    div[data-testid="stToggle"] label,
    div[data-testid="stToggle"] label p {
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: #e2e8f0 !important;
    }
    div[data-testid="stExpander"] {
        background: rgba(15, 23, 42, 0.72) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 0.75rem !important;
    }
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary p {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }

    .focus-banner {
        background: rgba(15, 23, 42, 0.84);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 0.75rem;
        padding: 0.9rem 1.25rem;
        margin-bottom: 1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .focus-stat-row {
        display: flex;
        flex-wrap: wrap;
        gap: 1.75rem;
    }
    .focus-stat-label {
        font-size: 0.7rem;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .focus-stat-val {
        font-size: 1.15rem;
        font-weight: 700;
        font-family: "JetBrains Mono", Consolas, monospace;
    }
    .section-header {
        margin-bottom: 0.75rem;
    }
    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.2rem 0;
    }
    .section-desc {
        font-size: 0.84rem;
        color: #94a3b8;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Paths
DATA_DIR = "data"
BIN_PATH = os.path.join(DATA_DIR, "karachi_network.bin")
METADATA_PATH = os.path.join(DATA_DIR, "karachi_network_metadata.json")
SNAPSHOT_DIR = os.path.join(DATA_DIR, "snapshots")

TIER_BENCHMARK_DIRS = {
    "Tier 2: Metropolitan Karachi (1M Cars, 3,600s)": os.path.join(DATA_DIR, "benchmarks", "tier2_1m_3600s"),
    "Tier 1: Urban Core (500k Cars, 3,600s)": os.path.join(DATA_DIR, "benchmarks", "tier1_500k_3600s"),
    "Tier 3: Regional Mega-Corridor (2M Cars, 3,600s)": os.path.join(DATA_DIR, "benchmarks", "tier3_2m_3600s"),
}


@st.cache_data(show_spinner=False)
def get_cached_network_geometry() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Loads and caches the binary road network."""
    return visualizer.load_network_geometry(BIN_PATH, METADATA_PATH)


@st.cache_data(show_spinner=False)
def get_cached_snapshot(snapshot_path: str) -> pd.DataFrame:
    """Loads and caches a single microscopic simulation snapshot."""
    return visualizer.load_snapshot(snapshot_path)


@st.cache_data(show_spinner=False)
def get_cached_merged_telemetry(snapshot_path: str) -> pd.DataFrame:
    """Loads snapshot and merges with cached road network geometry."""
    network_df, _ = get_cached_network_geometry()
    snapshot_df = get_cached_snapshot(snapshot_path)
    return visualizer.merge_telemetry(network_df, snapshot_df)


def discover_available_snapshots() -> Tuple[List[int], Dict[int, str]]:
    """Scans snapshot directory and returns sorted available timesteps."""
    files = glob.glob(os.path.join(SNAPSHOT_DIR, "snapshot_t*.csv"))
    step_to_path: Dict[int, str] = {}
    for f in files:
        basename = os.path.basename(f)
        try:
            step_str = basename.replace("snapshot_t", "").replace(".csv", "")
            step_num = int(step_str)
            step_to_path[step_num] = f
        except ValueError:
            continue
    return sorted(step_to_path.keys()), step_to_path


def _prewarm_deck_worker(step_to_path_items: Tuple[Tuple[int, str], ...]):
    """Background worker pre-warming simulation playback frames into RAM."""
    try:
        network_df, metadata = get_cached_network_geometry()
        viewports = visualizer.get_viewport_presets(metadata)
        default_viewport = viewports.get("Metropolitan Overview")
        for step, path in step_to_path_items:
            key = (
                step,
                "Metropolitan Overview",
                "Major Arteries + Active Traffic",
                False,
                True,
            )
            if key not in visualizer._DECK_CACHE:
                try:
                    snap_df = visualizer.load_snapshot(path)
                    m_df = visualizer.merge_telemetry(network_df, snap_df)
                    visualizer.get_cached_traffic_deck(
                        merged_df=m_df,
                        metadata=metadata,
                        view_state=default_viewport,
                        show_zones=False,
                        scale_widths=True,
                        cache_key=key,
                    )
                except Exception:
                    pass
    except Exception:
        pass


@st.cache_resource(show_spinner=False)
def start_background_deck_prewarm(step_items_tuple: Tuple[Tuple[int, str], ...]) -> bool:
    """Spawns a single background thread on startup to pre-warm DeckGL frames into RAM."""
    worker_thread = threading.Thread(
        target=_prewarm_deck_worker,
        args=(step_items_tuple,),
        daemon=True,
    )
    worker_thread.start()
    return True


def _build_engine_profiles(benchmarks: Dict[str, Any]) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    """Constructs architecture selector options and stats from benchmark data."""
    hyb = benchmarks.get("hybrid", {})
    omp = benchmarks.get("openmp", {})
    mpi = benchmarks.get("mpi", {})
    cuda = benchmarks.get("cuda", {})
    seq = benchmarks.get("sequential", {})

    def _peak_idx(rts: List[float]) -> int:
        return int(np.argmin(rts)) if rts else 0

    hyb_rts = hyb.get("runtime_ms", [])
    hyb_idx = _peak_idx(hyb_rts)
    hyb_sp = hyb["speedup_vs_seq"][hyb_idx] if hyb.get("speedup_vs_seq") else 1.0
    hyb_tp = hyb["throughput_mcells"][hyb_idx] if hyb.get("throughput_mcells") else 0.0
    hyb_eff = hyb["efficiency_self"][hyb_idx] if hyb.get("efficiency_self") else 1.0
    hyb_rt = hyb_rts[hyb_idx] if hyb_rts else 0.0
    hyb_cfg = hyb["configs"][hyb_idx] if hyb.get("configs") else "Hybrid"

    omp_rts = omp.get("runtime_ms", [])
    omp_idx = _peak_idx(omp_rts)
    omp_sp = omp["speedup_vs_seq"][omp_idx] if omp.get("speedup_vs_seq") else 1.0
    omp_tp = omp["throughput_mcells"][omp_idx] if omp.get("throughput_mcells") else 0.0
    omp_eff = omp["efficiency_self"][omp_idx] if omp.get("efficiency_self") else 1.0
    omp_rt = omp_rts[omp_idx] if omp_rts else 0.0
    omp_t = omp["threads"][omp_idx] if omp.get("threads") else 8

    mpi_rts = mpi.get("runtime_ms", [])
    mpi_idx = _peak_idx(mpi_rts)
    mpi_sp = mpi["speedup_vs_seq"][mpi_idx] if mpi.get("speedup_vs_seq") else 1.0
    mpi_tp = mpi["throughput_mcells"][mpi_idx] if mpi.get("throughput_mcells") else 0.0
    mpi_eff = mpi["efficiency_self"][mpi_idx] if mpi.get("efficiency_self") else 1.0
    mpi_rt = mpi_rts[mpi_idx] if mpi_rts else 0.0
    mpi_r = mpi["ranks"][mpi_idx] if mpi.get("ranks") else 4

    cuda_sp = float(cuda.get("speedup_vs_seq", 1.0))
    cuda_tp = float(cuda.get("throughput_mcells", 0.0))
    cuda_rt = float(cuda.get("runtime_ms", 0.0))

    seq_tp = float(seq.get("throughput_mcells", 0.0))
    seq_rt = float(seq.get("runtime_ms", 0.0))

    def _fmt_rt(ms: float) -> str:
        return f"{ms / 1000.0:.2f} s" if ms >= 1000.0 else f"{ms:.1f} ms"

    options = [
        f"Hybrid MPI + OpenMP ({hyb_cfg} • {hyb_sp:.2f}×)",
        f"OpenMP Multi-Core ({omp_t} Threads • {omp_sp:.2f}×)",
        f"Distributed MS-MPI ({mpi_r} Ranks • {mpi_sp:.2f}×)",
        f"CUDA GPU RTX 4000 Ada ({cuda_sp:.2f}×)",
        "Sequential Baseline T1 (1.00×)",
    ]

    profiles = {
        options[0]: {
            "speedup": f"{hyb_sp:.2f}×",
            "throughput": f"{hyb_tp:,.1f} Mcells/s",
            "runtime": _fmt_rt(hyb_rt),
            "efficiency": f"{hyb_eff * 100.0:.1f}%",
            "note": f"Two-level decomposition ({hyb_cfg}) with non-blocking halo overlap",
        },
        options[1]: {
            "speedup": f"{omp_sp:.2f}×",
            "throughput": f"{omp_tp:,.1f} Mcells/s",
            "runtime": _fmt_rt(omp_rt),
            "efficiency": f"{omp_eff * 100.0:.1f}%",
            "note": f"Shared-memory {omp_t} threads with 64-byte padded private workspaces",
        },
        options[2]: {
            "speedup": f"{mpi_sp:.2f}×",
            "throughput": f"{mpi_tp:,.1f} Mcells/s",
            "runtime": _fmt_rt(mpi_rt),
            "efficiency": f"{mpi_eff * 100.0:.1f}%",
            "note": f"Spatial coordinate bisection across {mpi_r} MS-MPI processes",
        },
        options[3]: {
            "speedup": f"{cuda_sp:.2f}×",
            "throughput": f"{cuda_tp:,.1f} Mcells/s",
            "runtime": _fmt_rt(cuda_rt),
            "efficiency": "100.0% (SoA)",
            "note": "GPU-resident Structure-of-Arrays with lock-free atomicMin arbitration",
        },
        options[4]: {
            "speedup": "1.00×",
            "throughput": f"{seq_tp:,.1f} Mcells/s",
            "runtime": _fmt_rt(seq_rt),
            "efficiency": "100.0%",
            "note": "Single-thread C++ reference baseline (T1)",
        },
    }
    return options, profiles


def main():
    if not os.path.exists(BIN_PATH) or not os.path.exists(METADATA_PATH):
        st.error(
            f"Karachi road network assets missing in `{DATA_DIR}/`. "
            f"Please run `python scripts/preprocess_graph.py` first."
        )
        return

    network_df, metadata = get_cached_network_geometry()
    step_numbers, step_to_path = discover_available_snapshots()

    if not step_numbers:
        st.warning("No simulation snapshots found in `data/snapshots/`. Launch a run with `.\\bin\\karachiflow.exe --dev`.")
        return

    start_background_deck_prewarm(tuple(sorted(step_to_path.items())))

    # Initialize Session State
    if "active_step" not in st.session_state:
        st.session_state.active_step = step_numbers[-1]
    if "step_slider" not in st.session_state:
        st.session_state.step_slider = step_numbers[-1]
    if "is_playing" not in st.session_state:
        st.session_state.is_playing = False
    if "corridor_preset" not in st.session_state:
        st.session_state.corridor_preset = "Metropolitan Overview"
    if "display_mode" not in st.session_state:
        st.session_state.display_mode = "Major Arteries + Active Traffic"
    if "show_heatmap" not in st.session_state:
        st.session_state.show_heatmap = False
    if "highlight_deadlocks" not in st.session_state:
        st.session_state.highlight_deadlocks = True
    if "bench_tier" not in st.session_state:
        st.session_state.bench_tier = list(TIER_BENCHMARK_DIRS.keys())[0]
    if "bench_engine_idx" not in st.session_state:
        st.session_state.bench_engine_idx = 0

    def _step_prev():
        st.session_state.is_playing = False
        curr = st.session_state.active_step
        idx = max(0, step_numbers.index(curr) - 1) if curr in step_numbers else 0
        st.session_state.active_step = step_numbers[idx]
        st.session_state.step_slider = step_numbers[idx]

    def _step_next():
        st.session_state.is_playing = False
        curr = st.session_state.active_step
        idx = min(len(step_numbers) - 1, step_numbers.index(curr) + 1) if curr in step_numbers else 0
        st.session_state.active_step = step_numbers[idx]
        st.session_state.step_slider = step_numbers[idx]

    def _toggle_play():
        st.session_state.is_playing = not st.session_state.is_playing

    def _on_slider_change():
        st.session_state.is_playing = False
        st.session_state.active_step = st.session_state.step_slider

    selected_step = st.session_state.active_step
    if selected_step not in step_to_path:
        selected_step = step_numbers[-1]
        st.session_state.active_step = selected_step

    if "step_slider" not in st.session_state or st.session_state.step_slider != selected_step:
        st.session_state.step_slider = selected_step

    active_snapshot_path = step_to_path[selected_step]
    merged_df = get_cached_merged_telemetry(active_snapshot_path)

    # Core KPI Calculations from Live Snapshot
    active_cars = int(merged_df["vehicle_count"].sum())
    active_mask = merged_df["vehicle_count"] > 0
    active_segments = int(active_mask.sum())

    if active_segments > 0:
        avg_speed_cells = float(merged_df.loc[active_mask, "avg_speed"].mean())
        avg_speed_kmh = avg_speed_cells * visualizer.KMH_PER_CELL_PER_SEC
        jam_density_pct = float(merged_df.loc[active_mask, "density_pct"].mean())
    else:
        avg_speed_cells = 0.0
        avg_speed_kmh = 0.0
        jam_density_pct = 0.0

    deadlock_count = int((merged_df["congestion_status"] == "Standstill Gridlock (Deadlock)").sum())
    bottleneck_count = int((merged_df["congestion_status"] == "Severe Bottleneck (Queue)").sum())
    congested_count = deadlock_count + bottleneck_count
    total_cells = int(metadata.get("counts", {}).get("total_cells", 1))
    seg_count = int(metadata.get("counts", {}).get("segment_count", len(network_df)))
    network_occupancy = (active_cars / max(total_cells, 1)) * 100.0

    total_target_vehicles = 5000
    meta_path = os.path.join(SNAPSHOT_DIR, "snapshot_metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                s_meta = json.load(mf)
                total_target_vehicles = int(s_meta.get("total_vehicles", 5000))
        except Exception:
            pass
    total_target_vehicles = max(total_target_vehicles, active_cars)
    max_step = max(step_numbers[-1], 1)
    cumulative_injected = min(total_target_vehicles, int(round(total_target_vehicles * (selected_step / max_step))))
    completed_trips = max(0, cumulative_injected - active_cars)

    # 1. Clean Brand Header Bar (Dynamic Network Specs, No Benchmark Chip or Icon Clutter)
    st.markdown(
        f"""
        <div class="top-nav">
            <div class="nav-brand">
                <div class="brand-text-group">
                    <div class="brand-title">KarachiFlow</div>
                    <div class="brand-subtitle">Microscopic Urban Traffic & Parallel HPC Simulator</div>
                </div>
            </div>
            <div class="nav-meta">
                <span class="meta-pill">{seg_count:,} Segments • {total_cells / 1e6:.2f}M Cells • 7.5m</span>
                <span class="step-pill">Step t = {selected_step}s</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Live Simulation KPI Ribbon (5 Clean Metric Cards)
    kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
    with kpi_col1:
        st.metric("Active Vehicles", f"{active_cars:,}", f"{network_occupancy:.1f}% network capacity", delta_color="off")
    with kpi_col2:
        st.metric("Completed Trips", f"{completed_trips:,}", f"{(completed_trips / max(total_target_vehicles, 1)) * 100:.1f}% of target", delta_color="off")
    with kpi_col3:
        st.metric("Network Average Speed", f"{avg_speed_kmh:.1f} km/h", f"{avg_speed_cells:.2f} cells/s", delta_color="off")
    with kpi_col4:
        st.metric("Jam Density", f"{jam_density_pct:.1f}%", f"{congested_count:,} congested segments", delta_color="off")
    with kpi_col5:
        st.metric("Detected Deadlocks", f"{deadlock_count:,}", f"{(deadlock_count / max(active_segments, 1)) * 100:.1f}% of active", delta_color="off")

    # 3. Presentation Tabs
    tab1, tab2, tab3 = st.tabs([
        "City Traffic Replay",
        "Parallel Benchmarks",
        "What-If & Scaling Analysis",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: City Traffic Replay
    # -------------------------------------------------------------------------
    with tab1:
        viewports = visualizer.get_viewport_presets(metadata)
        active_viewport = viewports.get(st.session_state.corridor_preset, viewports["Metropolitan Overview"])

        deck_cache_key = (
            selected_step,
            st.session_state.corridor_preset,
            st.session_state.display_mode,
            st.session_state.show_heatmap,
            st.session_state.highlight_deadlocks,
        )
        deck = visualizer.get_cached_traffic_deck(
            merged_df=merged_df,
            metadata=metadata,
            view_state=active_viewport,
            display_mode=st.session_state.display_mode,
            show_zones=False,
            show_heatmap=st.session_state.show_heatmap,
            highlight_deadlocks=st.session_state.highlight_deadlocks,
            scale_widths=True,
            cache_key=deck_cache_key,
        )
        st.pydeck_chart(deck, width="stretch", height=510)

        st.markdown(
            """
            <div class="control-dock">
                <div class="dock-header-row">
                    <div class="dock-title">Simulation Transport & Map Layers</div>
                    <div class="compact-legend">
                        <span class="legend-chip"><span class="dot-green"></span> Free Flow (≥70%)</span>
                        <span class="legend-chip"><span class="dot-amber"></span> Moderate (35–70%)</span>
                        <span class="legend-chip"><span class="dot-red"></span> Bottleneck (5–35%)</span>
                        <span class="legend-chip"><span class="dot-deadlock"></span> Deadlock (≤5%)</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Row 1: Playback Controls & Timeline Slider
        t_col1, t_col2, t_col3, t_col4 = st.columns([0.85, 1.05, 0.85, 5.5])
        with t_col1:
            st.button("◀ Prev", on_click=_step_prev, key="btn_prev", width="stretch")
        with t_col2:
            play_label = "⏸ Pause" if st.session_state.is_playing else "▶ Play"
            st.button(play_label, on_click=_toggle_play, key="btn_play", width="stretch")
        with t_col3:
            st.button("Next ▶", on_click=_step_next, key="btn_next", width="stretch")
        with t_col4:
            st.select_slider(
                "Simulation Timeline Step",
                options=step_numbers,
                format_func=lambda s: f"t = {s}s",
                key="step_slider",
                on_change=_on_slider_change,
                label_visibility="collapsed",
            )

        # Row 2: Corridor Focus, Display Filter, and Map Overlays
        c_corridor, c_filter, c_heat, c_dead = st.columns([1.4, 1.4, 1.0, 1.0])
        with c_corridor:
            def _on_corridor_change():
                st.session_state.corridor_preset = st.session_state.corridor_select

            corridor_keys = list(viewports.keys())
            st.selectbox(
                "Corridor Focus",
                corridor_keys,
                index=corridor_keys.index(st.session_state.corridor_preset) if st.session_state.corridor_preset in corridor_keys else 0,
                key="corridor_select",
                on_change=_on_corridor_change,
            )
        with c_filter:
            def _on_filter_change():
                st.session_state.display_mode = st.session_state.filter_select

            filter_options = [
                "Major Arteries + Active Traffic",
                "Active Traffic Only",
                "Congested Corridors Only",
                "Severe Bottlenecks Only",
                "Standstill Deadlocks Only",
                "Complete Road Network",
            ]
            st.selectbox(
                "Display Filter",
                filter_options,
                index=filter_options.index(st.session_state.display_mode) if st.session_state.display_mode in filter_options else 0,
                key="filter_select",
                on_change=_on_filter_change,
            )
        with c_heat:
            st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
            st.toggle("Bottleneck Heatmap", key="show_heatmap")
        with c_dead:
            st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
            st.toggle("Deadlock Halos", key="highlight_deadlocks")

        with st.expander("Network Diagnostics & Top Bottlenecks", expanded=False):
            d_col1, d_col2 = st.columns(2)
            with d_col1:
                st.markdown("**Citywide Congestion Distribution**")
                dist_data = {
                    "Congestion State": [
                        "Free Flow (Normal)",
                        "Moderate Flow (Slowing)",
                        "Severe Bottleneck (Queue)",
                        "Standstill Gridlock (Deadlock)",
                    ],
                    "Segment Count": [
                        int((merged_df["congestion_status"] == "Free Flow (Normal)").sum()),
                        int((merged_df["congestion_status"] == "Moderate Flow (Slowing)").sum()),
                        int((merged_df["congestion_status"] == "Severe Bottleneck (Queue)").sum()),
                        deadlock_count,
                    ],
                }
                st.dataframe(pd.DataFrame(dist_data), width="stretch", hide_index=True)
            with d_col2:
                st.markdown("**Top Critical Congestion Hotspots**")
                hotspots = (
                    merged_df[merged_df["vehicle_count"] > 0]
                    .sort_values(by=["density_ratio", "vehicle_count"], ascending=[False, False])
                    .head(10)[["segment_id", "lanes", "vehicle_count", "avg_speed_kmh", "density_pct", "congestion_status"]]
                )
                st.dataframe(hotspots, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 2: Parallel Benchmarks (Multi-Tier Interactive Study)
    # -------------------------------------------------------------------------
    with tab2:
        sel_col1, sel_col2 = st.columns([1.1, 1.1])
        with sel_col1:
            tier_options = list(TIER_BENCHMARK_DIRS.keys())
            selected_tier = st.selectbox(
                "Benchmark Tier (3,600 Simulated Seconds)",
                tier_options,
                index=tier_options.index(st.session_state.bench_tier) if st.session_state.bench_tier in tier_options else 0,
                key="tier_select",
            )
            st.session_state.bench_tier = selected_tier

        tier_dir = TIER_BENCHMARK_DIRS.get(selected_tier, os.path.join(DATA_DIR, "benchmarks"))
        if not os.path.exists(os.path.join(tier_dir, "scaling_data.csv")):
            tier_dir = os.path.join(DATA_DIR, "benchmarks")

        tier_benchmarks = metrics_plotter.load_benchmark_data(data_dir=tier_dir)
        engine_options, engine_profiles = _build_engine_profiles(tier_benchmarks)

        with sel_col2:
            curr_idx = min(st.session_state.bench_engine_idx, len(engine_options) - 1)
            selected_engine = st.selectbox(
                "Execution Architecture",
                engine_options,
                index=curr_idx,
                key="engine_select",
            )
            st.session_state.bench_engine_idx = engine_options.index(selected_engine)

        active_profile = engine_profiles[selected_engine]

        st.markdown(
            f"""
            <div class="focus-banner">
                <div>
                    <div class="focus-stat-label">Selected Architecture • {selected_tier.split(":")[0]}</div>
                    <div style="font-size: 1.08rem; font-weight: 700; color: #7dd3fc; margin-top: 0.15rem;">{selected_engine}</div>
                    <div style="font-size: 0.8rem; color: #94a3b8; margin-top: 0.15rem;">{active_profile["note"]}</div>
                </div>
                <div class="focus-stat-row">
                    <div>
                        <div class="focus-stat-label">Speedup vs T1</div>
                        <div class="focus-stat-val" style="color: #00e676;">{active_profile["speedup"]}</div>
                    </div>
                    <div>
                        <div class="focus-stat-label">Throughput</div>
                        <div class="focus-stat-val" style="color: #f8fafc;">{active_profile["throughput"]}</div>
                    </div>
                    <div>
                        <div class="focus-stat-label">Runtime</div>
                        <div class="focus-stat-val" style="color: #38bdf8;">{active_profile["runtime"]}</div>
                    </div>
                    <div>
                        <div class="focus-stat-label">Efficiency</div>
                        <div class="focus-stat-val" style="color: #ffd600;">{active_profile["efficiency"]}</div>
                    </div>
                </div>
            </div>
            <div style="font-size: 0.78rem; color: #94a3b8; margin: -0.45rem 0 0.85rem 0.2rem; font-family: 'JetBrains Mono', Consolas, monospace;">
                Testbed: Intel Core i7-14700 (20T) • NVIDIA RTX 4000 Ada (20 GB) • 1 Simulated Hour (3,600 Steps, Zero Disk I/O)
            </div>
            """,
            unsafe_allow_html=True,
        )

        b_col1, b_col2 = st.columns(2)
        with b_col1:
            fig_sp = metrics_plotter.plot_speedup_curves(tier_benchmarks, "Speedup vs Sequential Baseline")
            st.plotly_chart(fig_sp, width="stretch")
        with b_col2:
            fig_eff = metrics_plotter.plot_efficiency_curves(tier_benchmarks)
            st.plotly_chart(fig_eff, width="stretch")

        b_col3, b_col4 = st.columns(2)
        with b_col3:
            fig_gpu = metrics_plotter.plot_gpu_vs_cpu_comparison(tier_benchmarks)
            st.plotly_chart(fig_gpu, width="stretch")
        with b_col4:
            fig_overhead = metrics_plotter.plot_mpi_communication_overhead(tier_benchmarks)
            st.plotly_chart(fig_overhead, width="stretch")

        st.markdown("### Performance Summary Matrix")
        summary_table = metrics_plotter.create_scaling_summary_table(tier_benchmarks)
        st.dataframe(summary_table, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 3: What-If & Scaling Analysis
    # -------------------------------------------------------------------------
    with tab3:
        root_benchmarks = metrics_plotter.load_benchmark_data(data_dir=os.path.join(DATA_DIR, "benchmarks"))
        what_if = root_benchmarks.get("what_if", {})
        scen_a = what_if.get("scenario_a", {})
        scen_b = what_if.get("scenario_b", {})

        st.markdown(
            """
            <div class="section-header">
                <h3 class="section-title">Shahrah-e-Faisal Expressway Bottleneck & Weak Scaling Analysis</h3>
                <p class="section-desc">
                    Counterfactual morning rush-hour incident near Karsaz Flyover (2-lane capacity choke) paired with proportional weak scaling behavior.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        w_kpi1, w_kpi2, w_kpi3 = st.columns(3)
        with w_kpi1:
            st.metric("Normal Arterial Speed", f"{scen_a.get('avg_speed_kmh', 54.0):.1f} km/h", "Unobstructed free-flow baseline", delta_color="off")
        with w_kpi2:
            st.metric("Incident Average Speed", f"{scen_b.get('avg_speed_kmh', 14.2):.1f} km/h", f"-{scen_b.get('spillover_speed_drop_pct', 73.7):.1f}% arterial speed collapse", delta_color="off")
        with w_kpi3:
            max_q = max(scen_b.get("queue_km", [7.1]))
            st.metric("Peak Shockwave Queue", f"{max_q:.1f} km", f"{scen_b.get('completed_trips', 1140):,} trips completed vs {scen_a.get('completed_trips', 4982):,} normal", delta_color="off")

        fig_whatif = metrics_plotter.plot_what_if_bottleneck_scenario(root_benchmarks)
        st.plotly_chart(fig_whatif, width="stretch")

        w_col1, w_col2 = st.columns(2)
        with w_col1:
            fig_weak = metrics_plotter.plot_weak_scaling_curves(root_benchmarks)
            st.plotly_chart(fig_weak, width="stretch")
        with w_col2:
            fig_runtime = metrics_plotter.plot_runtime_comparison(tier_benchmarks)
            st.plotly_chart(fig_runtime, width="stretch")

    # Auto-play tick loop
    if st.session_state.is_playing:
        time.sleep(0.8)
        curr_step = st.session_state.active_step
        next_idx = (step_numbers.index(curr_step) + 1) % len(step_numbers) if curr_step in step_numbers else 0
        st.session_state.active_step = step_numbers[next_idx]
        try:
            st.session_state.step_slider = step_numbers[next_idx]
        except Exception:
            pass
        st.rerun()


if __name__ == "__main__":
    main()
