"""NASA Bioscience Publications Dashboard (Streamlit + PyVis).

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import math
from typing import Any

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from config import PROCESSED_DATA_PATH
from src.graph_builder import (
    build_knowledge_graph,
    get_graph_stats,
    get_related_studies,
    get_research_gaps,
    get_subgraph_for_query,
)

st.set_page_config(
    page_title="NASA Bioscience Knowledge Graph",
    layout="wide",
)

NODE_TYPES: list[str] = ["study", "organism", "factor", "assay", "concept"]

NODE_COLORS: dict[str, str] = {
    "study": "#7C5CFF",     # soft purple
    "organism": "#4CC38A",  # mint green
    "factor": "#F5A623",    # amber
    "assay": "#3B82F6",     # clean blue
    "concept": "#9CA3AF",   # soft gray
}

NODE_LEVELS: dict[str, int] = {
    "organism": 0,
    "factor": 1,
    "study": 2,
    "assay": 3,
    "concept": 4,
}

LAYOUT_MODES: list[str] = [
    "Clustered Organic",
    "Structured Hierarchy",
    "Concentric Rings",
]

PYVIS_OPTIONS = json.dumps(
    {
        "interaction": {
            "hover": True,
            "tooltipDelay": 100,
            "navigationButtons": False,
            "keyboard": True,
            "hideEdgesOnDrag": True,
        },
        "physics": {
            "enabled": True,
            "solver": "forceAtlas2Based",
            "forceAtlas2Based": {
                "gravitationalConstant": -120,
                "centralGravity": 0.008,
                "springLength": 150,
                "springConstant": 0.04,
                "damping": 0.4,
                "avoidOverlap": 1.0,
            },
            "stabilization": {
                "enabled": True,
                "iterations": 250,
                "updateInterval": 25,
                "fit": True,
            },
        },
        "edges": {
            "width": 1.4,
            "arrows": {"to": {"enabled": True, "type": "arrow", "scaleFactor": 0.9}},
            "smooth": {"enabled": True, "type": "curvedCW", "roundness": 0.12},
            "color": {
                "color": "rgba(255, 255, 255, 0.75)",
                "highlight": "#FFFFFF",
                "hover": "#FFFFFF",
            },
        },
        "nodes": {
            "shape": "dot",
            "borderWidth": 1,
            "borderWidthSelected": 2,
            "scaling": {"min": 8, "max": 24},
            "font": {
                "size": 12,
                "color": "#F3F4F6",
                "face": "Inter, sans-serif",
            },
        },
    }
)

OBSIDIAN_GRAPH_CSS = """
<style type="text/css">
  html, body {
    margin: 0 !important;
    padding: 0 !important;
    background-color: #0B0B0F !important;
    overflow: hidden !important;
    border: none !important;
  }
  .card {
    background-color: #0B0B0F !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    margin: 0 !important;
    padding: 0 !important;
  }
  .card-body {
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
  }
  #mynetwork {
    background-color: #0B0B0F !important;
    border: none !important;
    outline: none !important;
    width: 100% !important;
    height: 550px !important;
    margin: 0 !important;
    padding: 0 !important;
  }
  body.is-fullscreen #mynetwork,
  #mynetwork:fullscreen {
    width: 100vw !important;
    height: 100vh !important;
    background-color: #0B0B0F !important;
  }
  #graph-toolbar {
    position: fixed;
    top: 14px;
    right: 14px;
    z-index: 9999;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px;
    background: rgba(19, 19, 24, 0.70);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 10px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
  }
  .graph-tb-btn {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 10px;
    border-radius: 7px;
    border: 1px solid transparent;
    background: transparent;
    color: #E4E4E7;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    white-space: nowrap;
  }
  .graph-tb-btn:hover {
    background: rgba(124, 92, 255, 0.18);
    border-color: rgba(124, 92, 255, 0.40);
    color: #FFFFFF;
  }
  .graph-tb-divider {
    width: 1px;
    height: 16px;
    background: rgba(255, 255, 255, 0.10);
  }
  div.vis-tooltip {
    background: rgba(19, 19, 24, 0.88) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    color: #FAFAFA !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-size: 12px !important;
    line-height: 1.45 !important;
    max-width: 320px !important;
    white-space: pre-wrap !important;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
  }
  #edge-popover {
    position: fixed;
    right: 16px;
    bottom: 16px;
    z-index: 9999;
    display: none;
    min-width: 260px;
    max-width: 360px;
    padding: 14px 16px;
    background: rgba(19, 19, 24, 0.78);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 14px;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    color: #FAFAFA;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
  }
  #edge-popover.visible {
    display: block;
    animation: popoverIn 0.16s ease-out;
  }
  @keyframes popoverIn {
    from { opacity: 0; transform: translateY(6px) scale(0.98); }
    to { opacity: 1; transform: translateY(0) scale(1); }
  }
  .edge-popover-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
  }
  .edge-popover-eyebrow {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #A78BFA;
  }
  #edge-popover-close {
    width: 22px;
    height: 22px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 6px;
    color: #D4D4D8;
    font-size: 14px;
    line-height: 1;
    cursor: pointer;
    padding: 0;
  }
  #edge-popover-close:hover {
    background: rgba(255, 255, 255, 0.14);
    color: #FFFFFF;
  }
  .edge-popover-triple {
    font-size: 12.5px;
    line-height: 1.5;
    color: #E4E4E7;
    margin-bottom: 10px;
    word-break: break-word;
  }
  .edge-popover-triple .rel-pill {
    display: inline-block;
    margin: 0 4px;
    padding: 1px 7px;
    border-radius: 999px;
    background: rgba(124, 92, 255, 0.22);
    border: 1px solid rgba(124, 92, 255, 0.45);
    color: #FFFFFF;
    font-weight: 600;
    font-size: 11.5px;
  }
  .edge-popover-studies {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    align-items: center;
  }
  .edge-popover-study-label {
    font-size: 10.5px;
    color: #8E8E98;
    margin-right: 3px;
  }
  .edge-popover-study-badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 6px;
    background: #1F1B33;
    border: 1px solid #3B3166;
    color: #C4B5FD;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.02em;
  }
</style>
"""

SAAS_THEME_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

  /* Subtle CPU-friendly ambient aurora animation (transform-only GPU compositing) */
  @keyframes ambientGlow {
    0% {
      transform: translate3d(-2%, -2%, 0) scale(1);
    }
    50% {
      transform: translate3d(2%, 1.5%, 0) scale(1.04);
    }
    100% {
      transform: translate3d(-1%, 3%, 0) scale(1.02);
    }
  }

  /* Base typography & deep obsidian canvas (keep Material icon font intact) */
  html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: #09090B !important;
    color: #FAFAFA !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    -webkit-font-smoothing: antialiased;
  }

  .stApp {
    position: relative;
    overflow-x: hidden;
  }

  .stApp::before {
    content: "";
    position: fixed;
    inset: -15%;
    z-index: 0;
    pointer-events: none;
    background:
      radial-gradient(48% 42% at 18% 18%, rgba(110, 86, 207, 0.16) 0%, rgba(110, 86, 207, 0) 70%),
      radial-gradient(44% 40% at 82% 24%, rgba(59, 130, 246, 0.10) 0%, rgba(59, 130, 246, 0) 70%),
      radial-gradient(42% 38% at 54% 84%, rgba(76, 195, 138, 0.08) 0%, rgba(76, 195, 138, 0) 72%);
    animation: ambientGlow 20s ease-in-out infinite alternate;
    will-change: transform;
  }

  [data-testid="stAppViewContainer"],
  section[data-testid="stMain"],
  header[data-testid="stHeader"] {
    position: relative;
    z-index: 1;
    background: transparent !important;
  }

  .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
  .stApp select, .stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  }

  .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    letter-spacing: -0.02em;
    color: #FAFAFA;
  }

  /* Tighter, intentional layout spacing */
  .block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1400px !important;
  }

  /* Hide Streamlit chrome & soften header bar */
  #MainMenu,
  footer,
  [data-testid="stFooter"],
  [data-testid="stDecoration"],
  [data-testid="stToolbarActions"] {
    visibility: hidden !important;
    height: 0 !important;
  }

  header[data-testid="stHeader"] {
    background: rgba(9, 9, 11, 0.45) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: none !important;
  }

  /* Frosted-glass sidebar */
  section[data-testid="stSidebar"] {
    position: relative;
    z-index: 2;
    background: rgba(19, 19, 24, 0.55) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.09) !important;
    box-shadow: 8px 0 32px rgba(0, 0, 0, 0.35), inset -1px 0 0 rgba(255, 255, 255, 0.05) !important;
  }

  section[data-testid="stSidebar"] > div {
    background: transparent !important;
  }

  section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem !important;
  }

  section[data-testid="stSidebar"] label,
  section[data-testid="stSidebar"] label p {
    font-size: 12px !important;
    font-weight: 500 !important;
    color: #A1A1AA !important;
    letter-spacing: 0.01em;
  }

  /* Inputs, selects & multiselect containers */
  div[data-baseweb="input"] > div,
  div[data-baseweb="select"] > div {
    background-color: #18181C !important;
    border: 1px solid #2A2A32 !important;
    border-radius: 8px !important;
    color: #FAFAFA !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }

  div[data-baseweb="input"] > div:focus-within,
  div[data-baseweb="select"] > div:focus-within {
    border-color: #6E56CF !important;
    box-shadow: 0 0 0 1px #6E56CF !important;
  }

  div[data-baseweb="input"] input {
    color: #FAFAFA !important;
    font-size: 13px !important;
  }

  div[data-baseweb="input"] input::placeholder {
    color: #63636E !important;
  }

  /* Dropdown popover menu */
  div[data-baseweb="popover"] ul,
  ul[role="listbox"] {
    background-color: #141418 !important;
    border: 1px solid #2A2A32 !important;
    border-radius: 10px !important;
  }

  ul[role="listbox"] li:hover,
  ul[role="listbox"] li[aria-selected="true"] {
    background-color: #1F1B33 !important;
    color: #FAFAFA !important;
  }

  /* Multiselect chips — dark indigo pills (override Streamlit primary red) */
  :root {
    --primary-color: #7C5CFF !important;
  }

  span[data-baseweb="tag"],
  div[data-baseweb="tag"] {
    background-color: #1F1B33 !important;
    border: 1px solid #3B3166 !important;
    color: #C4B5FD !important;
    border-radius: 6px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    padding: 2px 6px !important;
  }

  span[data-baseweb="tag"] span,
  div[data-baseweb="tag"] span {
    color: #C4B5FD !important;
  }

  span[data-baseweb="tag"] svg,
  div[data-baseweb="tag"] svg {
    fill: #A78BFA !important;
  }

  /* Slider accent color — electric indigo across all Streamlit versions */
  div[data-baseweb="slider"] div[role="slider"],
  div[data-testid="stSlider"] div[role="slider"] {
    background-color: #7C5CFF !important;
    border: 2px solid #FAFAFA !important;
    box-shadow: 0 0 0 3px rgba(124, 92, 255, 0.28) !important;
  }

  div[data-baseweb="slider"] [data-testid="stTickBar"] div,
  div[data-testid="stSliderTickBar"] div {
    background-color: #2A2A32 !important;
  }

  div[data-testid="stSlider"] [data-testid="stThumbValue"],
  div[data-testid="stSliderThumbValue"] {
    color: #C4B5FD !important;
    font-size: 12px !important;
    font-weight: 600 !important;
  }

  div[data-baseweb="slider"] > div > div > div {
    background-color: #2A2A32 !important;
  }

  div[data-baseweb="slider"] > div > div > div > div,
  div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div:first-child > div {
    background: linear-gradient(90deg, #6E56CF, #7C5CFF) !important;
  }

  section[data-testid="stSidebar"] button[kind="primary"],
  button[kind="primary"] {
    background-color: #6E56CF !important;
    border-color: #7C5CFF !important;
    color: #FFFFFF !important;
  }

  div[data-baseweb="checkbox"] > div[aria-checked="true"],
  div[data-baseweb="radio"] input:checked + div {
    background-color: #7C5CFF !important;
    border-color: #7C5CFF !important;
  }

  /* Links & buttons */
  .stApp a {
    color: #A78BFA !important;
    text-decoration: none;
    transition: color 0.15s ease;
  }

  .stApp a:hover {
    color: #C4B5FD !important;
    text-decoration: underline;
  }

  a[data-testid="stLinkButton"],
  button[kind="secondary"],
  div[data-testid="stLinkButton"] a {
    background-color: #18181C !important;
    border: 1px solid #2A2A32 !important;
    border-radius: 8px !important;
    color: #FAFAFA !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    text-decoration: none !important;
    transition: border-color 0.15s ease, background-color 0.15s ease;
  }

  a[data-testid="stLinkButton"]:hover,
  button[kind="secondary"]:hover,
  div[data-testid="stLinkButton"] a:hover {
    background-color: #1F1F26 !important;
    border-color: #6E56CF !important;
    color: #FFFFFF !important;
  }

  /* Sleek Linear-style bottom-bordered tabs */
  button[data-baseweb="tab"] {
    background: transparent !important;
    color: #8E8E98 !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    padding: 10px 4px 12px 4px !important;
    margin-right: 22px !important;
    border: none !important;
    transition: color 0.15s ease;
  }

  button[data-baseweb="tab"]:hover {
    color: #FAFAFA !important;
  }

  button[data-baseweb="tab"][aria-selected="true"] {
    color: #FAFAFA !important;
    font-weight: 600 !important;
  }

  div[data-baseweb="tab-list"] {
    border-bottom: 1px solid #232329 !important;
    gap: 0 !important;
    margin-bottom: 1rem !important;
  }

  div[data-baseweb="tab-highlight"] {
    background-color: #7C5CFF !important;
    height: 2px !important;
    border-radius: 2px !important;
  }

  div[data-baseweb="tab-border"] {
    display: none !important;
  }

  /* Elevated frosted-glass bordered containers (graph frame, entity card, charts) */
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(19, 19, 24, 0.55) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 14px !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
    padding: 16px 18px !important;
  }

  /* Frosted-glass expanders (Tab 2 study cards) */
  div[data-testid="stExpander"] {
    background: rgba(19, 19, 24, 0.55) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 14px !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
    margin-bottom: 12px !important;
    overflow: hidden;
    transition: border-color 0.16s ease, background-color 0.16s ease;
  }

  div[data-testid="stExpander"]:hover {
    border-color: rgba(255, 255, 255, 0.18) !important;
    background: rgba(24, 24, 30, 0.62) !important;
  }

  div[data-testid="stExpander"] details {
    border: none !important;
    background: transparent !important;
  }

  div[data-testid="stExpander"] summary {
    padding: 14px 18px !important;
    color: #FAFAFA !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    letter-spacing: -0.01em;
  }

  div[data-testid="stExpander"] summary:hover {
    color: #C4B5FD !important;
  }

  div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    padding: 0 18px 18px 18px !important;
    border-top: 1px solid #1E1E24 !important;
    color: #D4D4D8 !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
  }

  /* Dataframes blend seamlessly with dark cards */
  div[data-testid="stDataFrame"] {
    border: 1px solid #232329 !important;
    border-radius: 10px !important;
    overflow: hidden;
  }

  /* Dividers */
  hr {
    border-color: #222226 !important;
    margin: 1.25rem 0 !important;
  }

  /* Seamless iframe inside framed graph card */
  iframe[title="streamlit_components_v1.html"],
  div[data-testid="stIFrame"] iframe,
  .stHtml iframe {
    border: none !important;
    border-radius: 0 0 14px 14px !important;
    background-color: #0B0B0F !important;
    display: block;
    width: 100% !important;
  }

  div[data-testid="stIFrame"] {
    padding: 0 !important;
    margin: 0 !important;
  }

  /* Custom SaaS components */
  .saas-header {
    padding: 4px 0 22px 0;
  }

  .saas-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background-color: #1A1A22;
    border: 1px solid #2E2E3A;
    color: #A78BFA;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 10px;
  }

  .saas-pill-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: #7C5CFF;
    box-shadow: 0 0 8px #7C5CFF;
  }

  .saas-title {
    margin: 0;
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #FAFAFA;
    line-height: 1.15;
  }

  .saas-subtitle {
    margin: 6px 0 0 0;
    font-size: 14px;
    color: #8E8E98;
    font-weight: 400;
  }

  .kpi-card {
    background: rgba(19, 19, 24, 0.55);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    padding: 18px 20px;
    min-height: 112px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: border-color 0.16s ease, background-color 0.16s ease;
    margin-bottom: 12px;
  }

  .kpi-card:hover {
    border-color: rgba(255, 255, 255, 0.18);
    background: rgba(24, 24, 30, 0.62);
  }

  .kpi-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #7E7E8A;
    margin-bottom: 8px;
  }

  .kpi-value {
    font-size: 28px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #FAFAFA;
    line-height: 1.15;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .kpi-value.entity {
    font-size: 22px;
    padding-top: 4px;
  }

  .kpi-badge {
    display: inline-flex;
    align-items: center;
    align-self: flex-start;
    margin-top: 10px;
    padding: 2px 8px;
    border-radius: 999px;
    background-color: #1C1A29;
    border: 1px solid #2E294A;
    color: #B4A5F5;
    font-size: 11px;
    font-weight: 500;
  }

  .kpi-badge.neutral {
    background-color: #1A1A20;
    border-color: #26262E;
    color: #8E8E98;
  }

  .graph-frame {
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    overflow: hidden;
    background-color: #0B0B0F;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    margin-bottom: 16px;
  }

  .graph-header-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 16px;
    background: rgba(19, 19, 24, 0.55);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-bottom: none;
    border-radius: 14px 14px 0 0;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
  }

  .graph-header-left {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .graph-header-title {
    font-size: 13px;
    font-weight: 600;
    color: #FAFAFA;
    letter-spacing: -0.01em;
  }

  .graph-count-pill {
    font-size: 11px;
    font-weight: 500;
    color: #8E8E98;
    background-color: #1A1A20;
    border: 1px solid #2A2A32;
    border-radius: 999px;
    padding: 2px 9px;
  }

  .legend-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }

  .legend-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    background-color: #18181D;
    border: 1px solid #26262F;
    color: #CBD5E1;
    font-size: 11.5px;
    font-weight: 500;
  }

  .legend-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }

  .study-link-card {
    background: rgba(19, 19, 24, 0.55);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    padding: 12px 14px;
    margin-bottom: 8px;
    transition: border-color 0.16s ease, background-color 0.16s ease;
  }

  .study-link-card:hover {
    border-color: rgba(255, 255, 255, 0.18);
    background: rgba(24, 24, 30, 0.62);
  }

  .study-link-top {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 4px;
  }

  .study-id-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    background-color: #1F1B33;
    border: 1px solid #3B3166;
    color: #C4B5FD;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.02em;
  }

  .study-link-title {
    font-size: 13.5px;
    font-weight: 600;
    color: #FAFAFA !important;
  }

  .study-link-summary {
    font-size: 12.5px;
    color: #8E8E98;
    line-height: 1.45;
    margin: 2px 0 0 0;
  }

  .sidebar-section-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #7E7E8A;
    margin: 0 0 12px 0;
  }

  .sidebar-footer-card {
    margin-top: 20px;
    padding: 12px 14px;
    background: rgba(19, 19, 24, 0.55);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06);
  }

  .sidebar-footer-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: #A1A1AA;
    margin-bottom: 8px;
  }

  .sidebar-footer-top strong {
    color: #FAFAFA;
  }

  .sidebar-progress-track {
    width: 100%;
    height: 4px;
    background-color: #24242B;
    border-radius: 999px;
    overflow: hidden;
  }

  .sidebar-progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #6E56CF, #9E8CFC);
    border-radius: 999px;
  }

  .section-eyebrow {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #7E7E8A;
    margin-bottom: 2px;
  }

  .section-title {
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: #FAFAFA;
    margin: 0 0 6px 0;
  }

  .section-desc {
    font-size: 13px;
    color: #8E8E98;
    margin: 0 0 14px 0;
    line-height: 1.5;
  }

  .summary-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #7E7E8A;
    margin: 14px 0 6px 0;
  }
</style>
"""

OBSIDIAN_HOVER_JS = """
<script type="text/javascript">
  (function () {
    if (typeof network === "undefined" || typeof nodes === "undefined" || typeof edges === "undefined") {
      return;
    }

    const origNodes = new Map();
    nodes.get().forEach((n) => {
      origNodes.set(n.id, {
        color: JSON.parse(JSON.stringify(n.color || {})),
        font: JSON.parse(JSON.stringify(n.font || { color: "#F3F4F6", size: 12, face: "Inter, sans-serif" })),
        borderWidth: n.borderWidth || 1,
      });
    });

    const origEdges = new Map();
    edges.get().forEach((e) => {
      origEdges.set(e.id, {
        color: JSON.parse(JSON.stringify(e.color || {
          color: "rgba(255, 255, 255, 0.75)",
          highlight: "#FFFFFF",
          hover: "#FFFFFF",
        })),
        width: e.width !== undefined ? e.width : 1.4,
        arrows: JSON.parse(JSON.stringify(e.arrows || {
          to: { enabled: true, type: "arrow", scaleFactor: 0.9 },
        })),
        label: "",
        font: { color: "rgba(255,255,255,0)", size: 1 },
        metaSource: e.metaSource || "",
        metaTarget: e.metaTarget || "",
        metaRelation: e.metaRelation || "",
        metaStudyIds: Array.isArray(e.metaStudyIds) ? e.metaStudyIds : [],
      });
    });

    const dimNodeColor = {
      background: "rgba(75, 75, 75, 0.20)",
      border: "rgba(110, 110, 110, 0.12)",
      highlight: { background: "rgba(75, 75, 75, 0.20)", border: "rgba(110, 110, 110, 0.12)" },
      hover: { background: "rgba(75, 75, 75, 0.20)", border: "rgba(110, 110, 110, 0.12)" },
    };
    const dimFont = { color: "rgba(229, 231, 235, 0.14)", size: 12, face: "Inter, sans-serif" };
    const dimEdgeHoverColor = {
      color: "rgba(255, 255, 255, 0.10)",
      highlight: "rgba(255, 255, 255, 0.10)",
      hover: "rgba(255, 255, 255, 0.10)",
    };
    const dimEdgeSelectColor = {
      color: "rgba(255, 255, 255, 0.18)",
      highlight: "rgba(255, 255, 255, 0.18)",
      hover: "rgba(255, 255, 255, 0.18)",
    };
    const focusEdgeColor = { color: "#FFFFFF", highlight: "#FFFFFF", hover: "#FFFFFF" };
    const selectedEdgeFont = {
      color: "#FFFFFF",
      size: 12,
      face: "Inter, sans-serif",
      background: "rgba(15, 15, 22, 0.9)",
      strokeWidth: 0,
      align: "middle",
    };
    const selectedEdgeArrows = { to: { enabled: true, type: "arrow", scaleFactor: 1.2 } };

    // Floating top-right glassmorphic toolbar (Fullscreen + Reset View)
    const toolbar = document.createElement("div");
    toolbar.id = "graph-toolbar";

    const fitBtn = document.createElement("button");
    fitBtn.className = "graph-tb-btn";
    fitBtn.type = "button";
    fitBtn.title = "Reset & center view";
    fitBtn.textContent = "⌖ Fit";

    const tbDivider = document.createElement("span");
    tbDivider.className = "graph-tb-divider";

    const fsBtn = document.createElement("button");
    fsBtn.className = "graph-tb-btn";
    fsBtn.type = "button";
    fsBtn.title = "Toggle fullscreen";
    fsBtn.textContent = "⛶ Fullscreen";

    toolbar.appendChild(fitBtn);
    toolbar.appendChild(tbDivider);
    toolbar.appendChild(fsBtn);
    document.body.appendChild(toolbar);

    const netEl = document.getElementById("mynetwork");

    function syncFullscreenState() {
      const isFs = Boolean(document.fullscreenElement || document.webkitFullscreenElement);
      document.body.classList.toggle("is-fullscreen", isFs);
      fsBtn.textContent = isFs ? "✕ Exit Fullscreen" : "⛶ Fullscreen";
      if (netEl) {
        netEl.style.width = isFs ? "100vw" : "100%";
        netEl.style.height = isFs ? "100vh" : "550px";
      }
      network.setSize(isFs ? "100vw" : "100%", isFs ? "100vh" : "550px");
      network.redraw();
      setTimeout(() => {
        network.fit({ animation: { duration: 350 } });
      }, 60);
    }

    fitBtn.addEventListener("click", function (ev) {
      ev.stopPropagation();
      network.fit({ animation: { duration: 400 } });
    });

    fsBtn.addEventListener("click", function (ev) {
      ev.stopPropagation();
      const target = document.documentElement;
      const isFs = Boolean(document.fullscreenElement || document.webkitFullscreenElement);
      if (!isFs) {
        const req = target.requestFullscreen || target.webkitRequestFullscreen;
        if (req) {
          Promise.resolve(req.call(target)).catch(() => {
            // Gracefully stay in inline view if browser blocks iframe fullscreen.
          });
        }
      } else {
        const exit = document.exitFullscreen || document.webkitExitFullscreen;
        if (exit) {
          Promise.resolve(exit.call(document)).catch(() => {});
        }
      }
    });

    document.addEventListener("fullscreenchange", syncFullscreenState);
    document.addEventListener("webkitfullscreenchange", syncFullscreenState);

    // Freeze physics once stabilized so dense graphs stay crisp and calm on CPU.
    network.on("stabilizationIterationsDone", function () {
      network.setOptions({ physics: false });
      network.fit({ animation: { duration: 300 } });
    });

    // Build floating frosted-glass edge detail popover safely using DOM APIs.
    const popover = document.createElement("div");
    popover.id = "edge-popover";
    const popHeader = document.createElement("div");
    popHeader.className = "edge-popover-header";
    const popEyebrow = document.createElement("span");
    popEyebrow.className = "edge-popover-eyebrow";
    popEyebrow.textContent = "Relationship Details";
    const closeBtn = document.createElement("button");
    closeBtn.id = "edge-popover-close";
    closeBtn.type = "button";
    closeBtn.setAttribute("aria-label", "Close edge details");
    closeBtn.textContent = "×";
    popHeader.appendChild(popEyebrow);
    popHeader.appendChild(closeBtn);

    const popTriple = document.createElement("div");
    popTriple.className = "edge-popover-triple";
    const popStudies = document.createElement("div");
    popStudies.className = "edge-popover-studies";

    popover.appendChild(popHeader);
    popover.appendChild(popTriple);
    popover.appendChild(popStudies);
    document.body.appendChild(popover);

    let selectedEdgeId = null;

    function restoreAllDefault() {
      const nodeUpdates = [];
      origNodes.forEach((orig, id) => {
        nodeUpdates.push({ id, color: orig.color, font: orig.font, borderWidth: orig.borderWidth });
      });
      nodes.update(nodeUpdates);

      const edgeUpdates = [];
      origEdges.forEach((orig, id) => {
        edgeUpdates.push({
          id,
          color: orig.color,
          width: orig.width,
          arrows: orig.arrows,
          label: "",
          font: orig.font,
        });
      });
      edges.update(edgeUpdates);
    }

    function applySelectedEdge(edgeId) {
      const meta = origEdges.get(edgeId);
      if (!meta) return;

      const edgeUpdates = [];
      origEdges.forEach((orig, id) => {
        if (id === edgeId) {
          edgeUpdates.push({
            id,
            color: focusEdgeColor,
            width: 3.0,
            arrows: selectedEdgeArrows,
            label: meta.metaRelation,
            font: selectedEdgeFont,
          });
        } else {
          edgeUpdates.push({
            id,
            color: dimEdgeSelectColor,
            width: 1.0,
            arrows: orig.arrows,
            label: "",
            font: orig.font,
          });
        }
      });
      edges.update(edgeUpdates);

      // Populate popover safely via textContent
      popTriple.textContent = "";
      const srcSpan = document.createElement("strong");
      srcSpan.textContent = meta.metaSource;
      const arrow1 = document.createTextNode(" → ");
      const relSpan = document.createElement("span");
      relSpan.className = "rel-pill";
      relSpan.textContent = meta.metaRelation || "related_to";
      const arrow2 = document.createTextNode(" → ");
      const dstSpan = document.createElement("strong");
      dstSpan.textContent = meta.metaTarget;
      popTriple.appendChild(srcSpan);
      popTriple.appendChild(arrow1);
      popTriple.appendChild(relSpan);
      popTriple.appendChild(arrow2);
      popTriple.appendChild(dstSpan);

      popStudies.textContent = "";
      const sLabel = document.createElement("span");
      sLabel.className = "edge-popover-study-label";
      sLabel.textContent = "Studies:";
      popStudies.appendChild(sLabel);
      if (meta.metaStudyIds.length > 0) {
        meta.metaStudyIds.forEach((sid) => {
          const badge = document.createElement("span");
          badge.className = "edge-popover-study-badge";
          badge.textContent = sid;
          popStudies.appendChild(badge);
        });
      } else {
        const noneSpan = document.createElement("span");
        noneSpan.className = "edge-popover-study-label";
        noneSpan.textContent = "—";
        popStudies.appendChild(noneSpan);
      }

      popover.classList.add("visible");
    }

    function clearEdgeSelection() {
      selectedEdgeId = null;
      popover.classList.remove("visible");
      restoreAllDefault();
    }

    closeBtn.addEventListener("click", function (ev) {
      ev.stopPropagation();
      clearEdgeSelection();
    });

    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && selectedEdgeId !== null) {
        clearEdgeSelection();
      }
    });

    network.on("click", function (params) {
      if (params.edges.length > 0 && params.nodes.length === 0) {
        selectedEdgeId = params.edges[0];
        applySelectedEdge(selectedEdgeId);
      } else if (params.edges.length === 0 && params.nodes.length === 0) {
        clearEdgeSelection();
      }
    });

    network.on("hoverNode", function (params) {
      const targetId = params.node;
      const connectedNodeIds = new Set(network.getConnectedNodes(targetId));
      connectedNodeIds.add(targetId);
      const connectedEdgeIds = new Set(network.getConnectedEdges(targetId));

      const nodeUpdates = [];
      origNodes.forEach((orig, id) => {
        if (id === targetId) {
          const hoveredColor = JSON.parse(JSON.stringify(orig.color));
          if (typeof hoveredColor === "object") {
            hoveredColor.border = "#F3F4F6";
          }
          nodeUpdates.push({
            id,
            color: hoveredColor,
            font: { ...orig.font, color: "#FFFFFF" },
            borderWidth: 2,
          });
        } else if (connectedNodeIds.has(id)) {
          nodeUpdates.push({
            id,
            color: orig.color,
            font: { ...orig.font, color: "#E5E7EB" },
            borderWidth: orig.borderWidth,
          });
        } else {
          nodeUpdates.push({
            id,
            color: dimNodeColor,
            font: dimFont,
            borderWidth: 0.5,
          });
        }
      });
      nodes.update(nodeUpdates);

      const edgeUpdates = [];
      origEdges.forEach((orig, id) => {
        if (id === selectedEdgeId) {
          edgeUpdates.push({
            id,
            color: focusEdgeColor,
            width: 3.0,
            arrows: selectedEdgeArrows,
            label: orig.metaRelation,
            font: selectedEdgeFont,
          });
        } else if (connectedEdgeIds.has(id)) {
          edgeUpdates.push({ id, color: focusEdgeColor, width: 1.8, arrows: orig.arrows, label: "", font: orig.font });
        } else {
          edgeUpdates.push({ id, color: dimEdgeHoverColor, width: 0.9, arrows: orig.arrows, label: "", font: orig.font });
        }
      });
      edges.update(edgeUpdates);
    });

    network.on("blurNode", function () {
      const nodeUpdates = [];
      origNodes.forEach((orig, id) => {
        nodeUpdates.push({ id, color: orig.color, font: orig.font, borderWidth: orig.borderWidth });
      });
      nodes.update(nodeUpdates);

      if (selectedEdgeId !== null) {
        applySelectedEdge(selectedEdgeId);
      } else {
        const edgeUpdates = [];
        origEdges.forEach((orig, id) => {
          edgeUpdates.push({
            id,
            color: orig.color,
            width: orig.width,
            arrows: orig.arrows,
            label: "",
            font: orig.font,
          });
        });
        edges.update(edgeUpdates);
      }
    });
  })();
</script>
"""


@st.cache_data(show_spinner=False)
def load_studies(path_str: str, mtime: float) -> list[dict[str, Any]]:
    """Load processed studies from disk, invalidated when the file mtime changes."""
    _ = mtime  # Included in cache key so edits to the JSON refresh automatically.
    with open(path_str, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else []


@st.cache_data(show_spinner=False)
def cached_build_graph(studies: list[dict[str, Any]]) -> nx.DiGraph:
    """Build and cache the NetworkX Knowledge Graph."""
    return build_knowledge_graph(studies)


def _snippet(text: str, max_len: int = 220) -> str:
    """Shorten long text cleanly for tooltips."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _study_matches_query(study: dict[str, Any], query: str) -> bool:
    """Return True if a study matches the keyword search across key text fields."""
    if not query:
        return True
    q = query.strip().lower()
    if not q:
        return True

    parts = [
        str(study.get("id", "")),
        str(study.get("title", "")),
        str(study.get("summary", "")),
        str(study.get("description", "")),
        str(study.get("mission", "")),
    ]
    for field in ("organism", "factor", "assay_type", "key_takeaways"):
        val = study.get(field, [])
        if isinstance(val, list):
            parts.extend(str(item) for item in val)
        elif val:
            parts.append(str(val))
    for triplet in study.get("triplets", []) or []:
        if isinstance(triplet, dict):
            parts.extend(
                str(triplet.get(k, "")) for k in ("subject", "relation", "object")
            )
    return q in " ".join(parts).lower()


def filter_studies(
    studies: list[dict[str, Any]],
    query: str,
    selected_organisms: list[str],
    selected_factors: list[str],
) -> list[dict[str, Any]]:
    """Filter studies using sidebar search, organism, and experimental factor selections."""
    org_set = {o.lower() for o in selected_organisms}
    factor_set = {f.lower() for f in selected_factors}

    filtered: list[dict[str, Any]] = []
    for study in studies:
        if not isinstance(study, dict):
            continue
        if org_set:
            study_orgs = {str(o).strip().lower() for o in (study.get("organism") or [])}
            if not (study_orgs & org_set):
                continue
        if factor_set:
            study_factors = {str(f).strip().lower() for f in (study.get("factor") or [])}
            if not (study_factors & factor_set):
                continue
        if not _study_matches_query(study, query):
            continue
        filtered.append(study)
    return filtered


def render_graph_header(node_count: int, edge_count: int, max_nodes: int) -> None:
    """Render the framed graph card header bar with compact node-type legend pills."""
    chips = []
    for ntype in NODE_TYPES:
        color = NODE_COLORS[ntype]
        label = html.escape(ntype.capitalize())
        chips.append(
            f"<span class='legend-chip'>"
            f"<span class='legend-dot' style='background:{color};'></span>{label}</span>"
        )
    st.markdown(
        f"""
        <div class="graph-header-bar">
          <div class="graph-header-left">
            <span class="graph-header-title">Interactive Knowledge Graph</span>
            <span class="graph-count-pill">{node_count} nodes · {edge_count} edges (max {max_nodes})</span>
          </div>
          <div class="legend-row">{''.join(chips)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    badge: str,
    *,
    is_entity: bool = False,
    neutral_badge: bool = False,
) -> None:
    """Render an elevated Linear-style dark KPI metric card."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_badge = html.escape(badge)
    value_cls = "kpi-value entity" if is_entity else "kpi-value"
    badge_cls = "kpi-badge neutral" if neutral_badge else "kpi-badge"
    st.markdown(
        f"""
        <div class="kpi-card">
          <div>
            <div class="kpi-label">{safe_label}</div>
            <div class="{value_cls}" title="{safe_value}">{safe_value}</div>
          </div>
          <span class="{badge_cls}">{safe_badge}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badges(study: dict[str, Any]) -> None:
    """Render compact HTML metadata badges for a study card."""
    badge_specs: list[tuple[str, str, str]] = []
    for org in (study.get("organism") or [])[:4]:
        badge_specs.append(("Organism", str(org), NODE_COLORS["organism"]))
    for fac in (study.get("factor") or [])[:4]:
        badge_specs.append(("Factor", str(fac), NODE_COLORS["factor"]))
    for assay in (study.get("assay_type") or [])[:3]:
        badge_specs.append(("Assay", str(assay), NODE_COLORS["assay"]))
    if study.get("release_date"):
        badge_specs.append(("Released", str(study["release_date"]), NODE_COLORS["study"]))
    if study.get("mission"):
        badge_specs.append(("Mission", str(study["mission"]), NODE_COLORS["concept"]))

    if not badge_specs:
        return

    chips = []
    for prefix, value, color in badge_specs:
        safe_prefix = html.escape(prefix)
        safe_val = html.escape(value)
        chips.append(
            f"<span style='display:inline-flex;align-items:center;gap:4px;"
            f"margin:12px 6px 2px 0;padding:3px 9px;border-radius:999px;font-size:11.5px;"
            f"border:1px solid {color}55;background:{color}18;color:#E4E4E7;'>"
            f"<span style='color:{color};font-weight:600;'>{safe_prefix}:</span> {safe_val}</span>"
        )
    st.markdown("".join(chips), unsafe_allow_html=True)


def compute_concentric_positions(
    subgraph: nx.DiGraph,
    spread: int = 150,
) -> dict[str, tuple[float, float]]:
    """Compute non-overlapping concentric ring coordinates grouped by node_type."""
    ring_order = ["study", "organism", "factor", "assay", "concept"]
    groups: dict[str, list[str]] = {ntype: [] for ntype in ring_order}
    for node, attrs in subgraph.nodes(data=True):
        ntype = str(attrs.get("node_type", "concept")).lower()
        groups.setdefault(ntype, []).append(node)

    scale = max(0.6, min(spread / 150.0, 2.2))
    positions: dict[str, tuple[float, float]] = {}
    current_radius = 0.0
    min_ring_gap = 150.0 * scale
    min_chord_spacing = 88.0 * scale

    for ntype in ring_order:
        nodes_in_ring = sorted(
            groups.get(ntype, []),
            key=lambda n: subgraph.degree(n),
            reverse=True,
        )
        count = len(nodes_in_ring)
        if count == 0:
            continue

        if count == 1 and current_radius == 0.0:
            positions[nodes_in_ring[0]] = (0.0, 0.0)
            current_radius = min_ring_gap
            continue

        # Ensure enough circumference so nodes and labels never stack.
        needed_radius = (count * min_chord_spacing) / (2.0 * math.pi)
        radius = max(current_radius + (0.0 if current_radius == 0.0 else min_ring_gap), needed_radius)
        if current_radius == 0.0:
            radius = max(min_ring_gap * 0.9, needed_radius)

        phase = (ring_order.index(ntype) * 0.35)
        for idx, node in enumerate(nodes_in_ring):
            angle = phase + (2.0 * math.pi * idx) / count
            positions[node] = (
                round(radius * math.cos(angle), 2),
                round(radius * math.sin(angle), 2),
            )
        current_radius = radius

    return positions


def build_pyvis_html(
    subgraph: nx.DiGraph,
    spring_length: int = 150,
    layout_mode: str = "Clustered Organic",
) -> str:
    """Convert a NetworkX subgraph into an interactive PyVis HTML string."""
    net = Network(
        height="550px",
        width="100%",
        directed=True,
        bgcolor="#0B0B0F",
        font_color="#F3F4F6",
    )

    node_count = subgraph.number_of_nodes()
    is_dense = node_count > 50
    default_edge_rgba = "rgba(255, 255, 255, 0.45)" if is_dense else "rgba(255, 255, 255, 0.75)"

    options = json.loads(PYVIS_OPTIONS)
    options["edges"]["color"]["color"] = default_edge_rgba

    concentric_pos: dict[str, tuple[float, float]] = {}
    if layout_mode == "Structured Hierarchy":
        options["layout"] = {
            "hierarchical": {
                "enabled": True,
                "direction": "LR",
                "sortMethod": "directed",
                "levelSeparation": max(200, int(spring_length * 1.6)),
                "nodeSpacing": 110,
                "treeSpacing": 180,
                "blockShifting": True,
                "edgeMinimization": True,
            }
        }
        options["physics"] = {"enabled": False}
    elif layout_mode == "Concentric Rings":
        concentric_pos = compute_concentric_positions(subgraph, spread=spring_length)
        options["physics"] = {"enabled": False}
    else:
        # Clustered Organic (forceAtlas2Based) — best separation for dense hub clusters.
        options["physics"] = {
            "enabled": True,
            "solver": "forceAtlas2Based",
            "forceAtlas2Based": {
                "gravitationalConstant": -120,
                "centralGravity": 0.008,
                "springLength": int(spring_length),
                "springConstant": 0.04,
                "damping": 0.4,
                "avoidOverlap": 1.0,
            },
            "stabilization": {
                "enabled": True,
                "iterations": 250,
                "updateInterval": 25,
                "fit": True,
            },
        }

    net.set_options(json.dumps(options))

    for node, attrs in subgraph.nodes(data=True):
        ntype = str(attrs.get("node_type", "concept")).lower()
        base_color = NODE_COLORS.get(ntype, NODE_COLORS["concept"])
        label = str(attrs.get("label", node))
        short_label = label if len(label) <= 26 else label[:25] + "…"
        degree = subgraph.degree(node)
        size = min(max(8 + (degree * 2.0), 8), 24)

        if ntype == "study":
            title_lines = [f"{label} — {attrs.get('title', 'Untitled')}"]
            if attrs.get("release_date"):
                title_lines.append(f"Released: {attrs['release_date']}")
            if attrs.get("summary"):
                title_lines.append(f"\n{_snippet(attrs['summary'], 240)}")
            tooltip = "\n".join(title_lines)
        else:
            study_count = len(attrs.get("study_ids") or [])
            tooltip = (
                f"{label}\n"
                f"Type: {ntype}\n"
                f"Connections: {degree} | Linked studies: {study_count}"
            )

        node_color = {
            "background": base_color,
            "border": base_color,
            "highlight": {"background": base_color, "border": "#F3F4F6"},
            "hover": {"background": base_color, "border": "#F3F4F6"},
        }

        node_kwargs: dict[str, Any] = {
            "label": short_label,
            "title": tooltip,
            "color": node_color,
            "shape": "dot",
            "size": size,
            "borderWidth": 1,
            "font": {"color": "#F3F4F6", "size": 12, "face": "Inter, sans-serif"},
        }
        if layout_mode == "Structured Hierarchy":
            node_kwargs["level"] = NODE_LEVELS.get(ntype, 4)
        elif layout_mode == "Concentric Rings" and node in concentric_pos:
            x_pos, y_pos = concentric_pos[node]
            node_kwargs["x"] = x_pos
            node_kwargs["y"] = y_pos
            node_kwargs["physics"] = False

        net.add_node(str(node), **node_kwargs)

    for src, dst, attrs in subgraph.edges(data=True):
        relations = attrs.get("relations") or [attrs.get("relation", "related_to")]
        rel_full = ", ".join(str(r) for r in relations)
        study_ids = [str(sid) for sid in (attrs.get("study_ids") or [])]
        src_label = str(subgraph.nodes[src].get("label", src))
        dst_label = str(subgraph.nodes[dst].get("label", dst))

        tooltip = f"{src_label} --[{rel_full}]--> {dst_label}"
        if study_ids:
            shown = ", ".join(study_ids[:6])
            suffix = f" (+{len(study_ids) - 6} more)" if len(study_ids) > 6 else ""
            tooltip += f"\nStudies: {shown}{suffix}"

        net.add_edge(
            str(src),
            str(dst),
            title=tooltip,
            width=1.4,
            color={
                "color": default_edge_rgba,
                "highlight": "#FFFFFF",
                "hover": "#FFFFFF",
            },
            arrows={"to": {"enabled": True, "type": "arrow", "scaleFactor": 0.9}},
            smooth={"enabled": True, "type": "curvedCW", "roundness": 0.12},
            metaSource=src_label,
            metaTarget=dst_label,
            metaRelation=rel_full,
            metaStudyIds=study_ids,
        )

    raw_html = net.generate_html()
    raw_html = raw_html.replace("</head>", f"{OBSIDIAN_GRAPH_CSS}</head>", 1)
    raw_html = raw_html.replace("</body>", f"{OBSIDIAN_HOVER_JS}</body>", 1)
    return raw_html


def main() -> None:
    """Render the Streamlit dashboard."""
    st.markdown(SAAS_THEME_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="saas-header">
          <div class="saas-pill">
            <span class="saas-pill-dot"></span>
            NASA OSDR &bull; AI KNOWLEDGE ENGINE
          </div>
          <h1 class="saas-title">NASA Bioscience Dashboard</h1>
          <p class="saas-subtitle">
            Explore space-biology research networks, AI-generated summaries, and under-researched scientific gaps.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not PROCESSED_DATA_PATH.exists():
        st.warning(
            f"Processed dataset not found at `{PROCESSED_DATA_PATH}`. "
            "Run the ingestion and NLP pipeline first:\n\n"
            "```bash\n"
            "python3 -m src.fetch_nasa --limit 10\n"
            "python3 -m src.nlp_pipeline --limit 5\n"
            "```"
        )
        st.stop()

    try:
        studies = load_studies(
            str(PROCESSED_DATA_PATH),
            PROCESSED_DATA_PATH.stat().st_mtime,
        )
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(
            f"Could not read `{PROCESSED_DATA_PATH}` ({exc}). "
            "Re-run `python3 -m src.fetch_nasa` and `python3 -m src.nlp_pipeline` to regenerate it."
        )
        st.stop()

    if not studies:
        st.warning(
            f"`{PROCESSED_DATA_PATH}` is empty. "
            "Run `python3 -m src.fetch_nasa` and `python3 -m src.nlp_pipeline` to populate it."
        )
        st.stop()

    full_graph = cached_build_graph(studies)
    studies_by_id = {
        str(s["id"]).upper(): s for s in studies if isinstance(s, dict) and s.get("id")
    }

    # --- Sidebar Filters ---
    st.sidebar.markdown("<div class='sidebar-section-label'>Filters &amp; Scope</div>", unsafe_allow_html=True)
    search_query = st.sidebar.text_input(
        "Keyword search",
        placeholder="e.g., microgravity, liver, RNA-seq",
        help="Matches study title, summary, organism, factor, assay, or KG entity.",
    )

    selected_node_types = st.sidebar.multiselect(
        "Node Types (Graph)",
        options=NODE_TYPES,
        default=NODE_TYPES,
        help="Choose which node categories appear in the Knowledge Graph view.",
    )

    all_organisms = sorted(
        {
            str(org).strip()
            for s in studies
            for org in (s.get("organism") or [])
            if str(org).strip()
        }
    )
    selected_organisms = st.sidebar.multiselect(
        "Organism",
        options=all_organisms,
        default=[],
    )

    all_factors = sorted(
        {
            str(fac).strip()
            for s in studies
            for fac in (s.get("factor") or [])
            if str(fac).strip()
        }
    )
    selected_factors = st.sidebar.multiselect(
        "Experimental Factor",
        options=all_factors,
        default=[],
    )

    max_nodes = st.sidebar.slider(
        "Max Graph Nodes",
        min_value=20,
        max_value=150,
        value=60,
        step=5,
        help="Caps visible nodes so PyVis stays fast and readable on CPU.",
    )

    edge_length = st.sidebar.slider(
        "Edge Length (Spread)",
        min_value=80,
        max_value=320,
        value=150,
        step=10,
        help="Stretches or tightens spacing between connected nodes.",
    )

    layout_mode = st.sidebar.selectbox(
        "Layout Mode",
        options=LAYOUT_MODES,
        index=0,
        help="Choose a structural graph layout algorithm to reduce congestion.",
    )

    filtered_studies = filter_studies(
        studies=studies,
        query=search_query,
        selected_organisms=selected_organisms,
        selected_factors=selected_factors,
    )
    ratio_pct = int(round((len(filtered_studies) / len(studies)) * 100)) if studies else 0
    st.sidebar.markdown(
        f"""
        <div class="sidebar-footer-card">
          <div class="sidebar-footer-top">
            <span>Showing <strong>{len(filtered_studies)}</strong> of <strong>{len(studies)}</strong> studies</span>
            <span>{ratio_pct}%</span>
          </div>
          <div class="sidebar-progress-track">
            <div class="sidebar-progress-fill" style="width:{ratio_pct}%;"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Use cached full graph when no study-level filter is active.
    if len(filtered_studies) == len(studies):
        active_graph = full_graph
    else:
        active_graph = cached_build_graph(filtered_studies)

    stats = get_graph_stats(active_graph)
    top_entity = stats["top_entities"][0] if stats["top_entities"] else None

    # --- Top KPI Row ---
    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        badge_text = "Filtered view" if len(filtered_studies) < len(studies) else "Full corpus"
        render_kpi_card("Total Studies", f"{len(filtered_studies)}", badge_text, neutral_badge=True)
    with col2:
        render_kpi_card(
            "Total Graph Nodes",
            f"{stats['total_nodes']}",
            f"{stats['study_count']} studies indexed",
            neutral_badge=True,
        )
    with col3:
        avg_deg = (
            round((2 * stats["total_edges"]) / stats["total_nodes"], 1)
            if stats["total_nodes"] > 0
            else 0.0
        )
        render_kpi_card("Total Graph Edges", f"{stats['total_edges']}", f"Avg {avg_deg} degree", neutral_badge=True)
    with col4:
        if top_entity:
            render_kpi_card(
                "Top Connected Entity",
                _snippet(top_entity["label"], 22),
                f"{top_entity['degree']} links ({top_entity['node_type']})",
                is_entity=True,
            )
        else:
            render_kpi_card("Top Connected Entity", "—", "No data", is_entity=True, neutral_badge=True)

    if not filtered_studies:
        st.info("No studies match the current filters. Try clearing or broadening your search.")
        st.stop()

    # --- Main Tabs ---
    tab_graph, tab_studies, tab_gaps = st.tabs(
        [
            "Knowledge Graph Explorer",
            "AI Summaries & Study Explorer",
            "Research Gaps & Insights",
        ]
    )

    # --- Tab 1: Knowledge Graph Explorer ---
    with tab_graph:
        if not selected_node_types:
            st.info("Select at least one node type in the sidebar to display the graph.")
        else:
            subgraph = get_subgraph_for_query(
                active_graph,
                query=search_query,
                node_types=selected_node_types,
                max_nodes=max_nodes,
            )

            if subgraph.number_of_nodes() == 0:
                st.info("No graph nodes match the selected keyword and node types.")
            else:
                # Visually fused graph header bar + framed PyVis canvas
                with st.container():
                    render_graph_header(
                        subgraph.number_of_nodes(),
                        subgraph.number_of_edges(),
                        max_nodes,
                    )
                    graph_html = build_pyvis_html(
                        subgraph,
                        spring_length=edge_length,
                        layout_mode=layout_mode,
                    )
                    st.markdown(
                        "<style>"
                        "div[data-testid='stVerticalBlock'] > div:has(.graph-header-bar) + div iframe "
                        "{ border: 1px solid rgba(255, 255, 255, 0.08) !important; border-top: none !important; "
                        "border-radius: 0 0 14px 14px !important; background-color: #0B0B0F !important; "
                        "box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35) !important; outline: none !important; }"
                        "div[data-testid='stVerticalBlock'] > div:has(.graph-header-bar) "
                        "{ margin-bottom: -16px !important; }"
                        "</style>",
                        unsafe_allow_html=True,
                    )
                    components.html(graph_html, height=552, scrolling=False)

                st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

                with st.container(border=True):
                    st.markdown(
                        "<div class='section-eyebrow'>Entity Traceability</div>"
                        "<div class='section-title'>Explore Connected Studies by Entity</div>"
                        "<div class='section-desc'>Select any concept, organism, factor, or assay in the current view to inspect its linked NASA OSDR studies.</div>",
                        unsafe_allow_html=True,
                    )

                    entity_options = sorted(
                        (
                            (
                                f"{attrs.get('label', node)}  •  {attrs.get('node_type', 'concept')}",
                                node,
                            )
                            for node, attrs in subgraph.nodes(data=True)
                            if attrs.get("node_type") != "study"
                        ),
                        key=lambda item: item[0].lower(),
                    )

                    if not entity_options:
                        st.caption("Include non-study node types to inspect connected studies.")
                    else:
                        label_to_node = {disp: nid for disp, nid in entity_options}
                        selected_display = st.selectbox(
                            "Select an entity",
                            options=[disp for disp, _ in entity_options],
                            index=0,
                            label_visibility="collapsed",
                        )
                        selected_node = label_to_node[selected_display]
                        connected_ids = get_related_studies(active_graph, selected_node)

                        if not connected_ids:
                            st.caption("No linked studies found for this entity.")
                        else:
                            st.markdown(
                                f"<div style='font-size:12px;color:#8E8E98;margin:6px 0 10px 0;'>"
                                f"<strong style='color:#FAFAFA;'>{len(connected_ids)}</strong> connected "
                                f"{'study' if len(connected_ids) == 1 else 'studies'}</div>",
                                unsafe_allow_html=True,
                            )
                            cards_html = []
                            for sid in connected_ids:
                                st_rec = studies_by_id.get(sid.upper())
                                safe_sid = html.escape(sid)
                                if not st_rec:
                                    cards_html.append(
                                        f"<div class='study-link-card'><span class='study-id-badge'>{safe_sid}</span></div>"
                                    )
                                    continue
                                safe_title = html.escape(str(st_rec.get("title") or "Untitled study"))
                                raw_url = str(st_rec.get("url") or "")
                                safe_url = html.escape(raw_url, quote=True)
                                safe_summary = html.escape(_snippet(st_rec.get("summary", ""), 210))
                                title_html = (
                                    f"<a class='study-link-title' href='{safe_url}' target='_blank' rel='noopener'>{safe_title}</a>"
                                    if raw_url
                                    else f"<span class='study-link-title'>{safe_title}</span>"
                                )
                                cards_html.append(
                                    f"""
                                    <div class="study-link-card">
                                      <div class="study-link-top">
                                        <span class="study-id-badge">{safe_sid}</span>
                                        {title_html}
                                      </div>
                                      <p class="study-link-summary">{safe_summary}</p>
                                    </div>
                                    """
                                )
                            st.markdown("".join(cards_html), unsafe_allow_html=True)

    # --- Tab 2: AI Summaries & Study Explorer ---
    with tab_studies:
        st.markdown(
            f"<div class='section-eyebrow'>Curated Corpus</div>"
            f"<div class='section-title'>AI Summaries &amp; Study Explorer</div>"
            f"<div class='section-desc'>Showing {len(filtered_studies)} matching NASA OSDR studies with AI-generated takeaways and extracted knowledge triplets.</div>",
            unsafe_allow_html=True,
        )
        for idx, study in enumerate(filtered_studies):
            sid = str(study.get("id", "Unknown"))
            title = str(study.get("title") or "Untitled study")
            with st.expander(f"{sid}  —  {title}", expanded=(idx == 0)):
                render_badges(study)

                st.markdown("<div class='summary-label'>AI Summary</div>", unsafe_allow_html=True)
                st.write(study.get("summary") or "No AI summary available.")

                takeaways = study.get("key_takeaways") or []
                if takeaways:
                    st.markdown("<div class='summary-label'>Key Takeaways</div>", unsafe_allow_html=True)
                    for bullet in takeaways:
                        st.markdown(f"- {bullet}")

                triplets = study.get("triplets") or []
                if triplets:
                    st.markdown("<div class='summary-label'>Extracted Knowledge Graph Triplets</div>", unsafe_allow_html=True)
                    trip_df = pd.DataFrame(
                        [
                            {
                                "Subject": t.get("subject", ""),
                                "Relation": t.get("relation", ""),
                                "Object": t.get("object", ""),
                            }
                            for t in triplets
                            if isinstance(t, dict)
                        ]
                    )
                    st.dataframe(trip_df, width="stretch", hide_index=True)

                url = study.get("url")
                if url:
                    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
                    st.link_button("Open on NASA OSDR ↗", url)

    # --- Tab 3: Research Gaps & Insights ---
    with tab_gaps:
        with st.container(border=True):
            st.markdown(
                "<div class='section-eyebrow'>Network Centrality</div>"
                "<div class='section-title'>Top 10 Most-Connected Entities</div>"
                "<div class='section-desc'>Entities ranked by total connections (degree) across the active Knowledge Graph.</div>",
                unsafe_allow_html=True,
            )
            top_entities = stats.get("top_entities") or []
            if top_entities:
                top_df = pd.DataFrame(top_entities)[["label", "node_type", "degree", "centrality"]]
                chart_df = top_df.set_index("label")[["degree"]].rename(
                    columns={"degree": "Connections (Degree)"}
                )
                st.bar_chart(chart_df, horizontal=True, color="#7C5CFF")
                st.dataframe(
                    top_df.rename(
                        columns={
                            "label": "Entity",
                            "node_type": "Type",
                            "degree": "Degree",
                            "centrality": "Degree Centrality",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No entity statistics available for the current filter selection.")

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown(
                "<div class='section-eyebrow'>Opportunity Matrix</div>"
                "<div class='section-title'>Under-Researched Gaps (Organism × Factor)</div>"
                "<div class='section-desc'>Prominent organism and experimental factor combinations with <strong>0 studies</strong> (unexplored) or <strong>1 study</strong> (under-researched). Pairs involving frequently studied topics are prioritized first.</div>",
                unsafe_allow_html=True,
            )
            gaps = get_research_gaps(active_graph, filtered_studies)
            if not gaps:
                st.info("No under-researched organism × factor gaps detected in the current selection.")
            else:
                gaps_df = pd.DataFrame(
                    [
                        {
                            "Organism": g["organism"],
                            "Factor": g["factor"],
                            "Gap Type": g["gap_type"].replace("_", " ").title(),
                            "Study Count": g["study_count"],
                            "Existing Studies": ", ".join(g["studies"]) if g["studies"] else "—",
                            "Interpretation": g["description"],
                        }
                        for g in gaps
                    ]
                )
                st.dataframe(gaps_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
