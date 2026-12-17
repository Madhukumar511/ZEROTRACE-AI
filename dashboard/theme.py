"""Midnight Glass design system: tokens, CSS injection, glass components, and Plotly theme."""

from __future__ import annotations

import html
from typing import Any, Sequence

import plotly.graph_objects as go
import streamlit as st

TOKENS: dict[str, str] = {
    "bg_primary": "#080F20",
    "bg_secondary": "#101D35",
    "bg_elevated": "#172B4D",
    "bg_deep": "#0B1428",
    "accent_blue": "#75B8FF",
    "accent_periwinkle": "#8B9DFF",
    "accent_violet": "#A78BFA",
    "text_primary": "#F4F7FF",
    "text_secondary": "#A5B2C8",
    "text_muted": "#6F809C",
    "glass_border": "rgba(255,255,255,0.10)",
    "subtle_divider": "rgba(255,255,255,0.06)",
}

CHART_COLORS = {
    "fp16": "#75B8FF",
    "fp16_fill": "rgba(117, 184, 255, 0.14)",
    "nf4": "#A78BFA",
    "nf4_fill": "rgba(167, 139, 250, 0.14)",
    "periwinkle": "#8B9DFF",
}

_DELTA_TONES = {
    "good": ("rgba(117, 184, 255, 0.14)", "rgba(117, 184, 255, 0.34)", "#9CD0FF"),
    "warn": ("rgba(167, 139, 250, 0.14)", "rgba(167, 139, 250, 0.34)", "#C9B7FF"),
    "neutral": ("rgba(139, 157, 255, 0.12)", "rgba(255, 255, 255, 0.12)", "#A5B2C8"),
}


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def inject_midnight_glass_css() -> None:
    """Inject Midnight Glass typography, atmospheric background, glass cards, and widget styles."""
    css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --mg-bg-primary: #080F20;
  --mg-bg-secondary: #101D35;
  --mg-bg-elevated: #172B4D;
  --mg-bg-deep: #0B1428;
  --mg-blue: #75B8FF;
  --mg-periwinkle: #8B9DFF;
  --mg-violet: #A78BFA;
  --mg-text-primary: #F4F7FF;
  --mg-text-secondary: #A5B2C8;
  --mg-text-muted: #6F809C;
  --mg-glass-border: rgba(255, 255, 255, 0.10);
  --mg-divider: rgba(255, 255, 255, 0.06);
  --mg-space-1: 4px;
  --mg-space-2: 8px;
  --mg-space-3: 12px;
  --mg-space-4: 16px;
  --mg-space-5: 20px;
  --mg-space-6: 24px;
  --mg-space-8: 32px;
  --mg-ease: cubic-bezier(0.22, 1, 0.36, 1);
}

/* Global Typography & Atmospheric Midnight Canvas */
html, body, [class*="css"], [data-testid="stAppViewContainer"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--mg-text-primary);
  line-height: 1.55;
}

[data-testid="stAppViewContainer"] {
  background-color: var(--mg-bg-primary);
  background-image:
    radial-gradient(920px 540px at 14% -6%, rgba(117, 184, 255, 0.13) 0%, rgba(117, 184, 255, 0.0) 68%),
    radial-gradient(760px 520px at 88% 8%, rgba(167, 139, 250, 0.10) 0%, rgba(167, 139, 250, 0.0) 65%),
    radial-gradient(840px 620px at 56% 92%, rgba(139, 157, 255, 0.07) 0%, rgba(139, 157, 255, 0.0) 70%),
    linear-gradient(180deg, #080F20 0%, #0B1428 52%, #080F20 100%);
  background-attachment: fixed;
  position: relative;
}

[data-testid="stAppViewContainer"]::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  opacity: 0.025;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 160 160' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}

[data-testid="stHeader"] {
  background: rgba(8, 15, 32, 0.58) !important;
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border-bottom: 1px solid var(--mg-divider);
}

.main .block-container {
  position: relative;
  z-index: 1;
  max-width: 1360px;
  padding-top: 2rem;
  padding-bottom: 3.5rem;
  animation: mgFadeIn 260ms var(--mg-ease);
}

@keyframes mgFadeIn {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}

@keyframes mgModalEnter {
  from { opacity: 0; transform: scale(0.97) translateY(4px); }
  to { opacity: 1; transform: scale(1) translateY(0); }
}

/* Headings & Mono Metadata */
h1, h2, h3, .mg-heading {
  font-family: 'Space Grotesk', 'Inter', sans-serif !important;
  color: var(--mg-text-primary) !important;
  letter-spacing: -0.02em;
  font-weight: 600 !important;
}

code, pre, .mg-mono {
  font-family: 'JetBrains Mono', ui-monospace, monospace !important;
}

p, li, span, label {
  color: var(--mg-text-secondary);
}

strong, b {
  color: var(--mg-text-primary);
}

hr {
  border: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.10), transparent);
  margin: 20px 0;
}

/* Frosted Glass Sidebar */
[data-testid="stSidebar"] {
  background: rgba(11, 20, 40, 0.78) !important;
  backdrop-filter: blur(22px);
  -webkit-backdrop-filter: blur(22px);
  border-right: 1px solid var(--mg-glass-border);
  box-shadow: 12px 0 40px rgba(0, 0, 0, 0.30);
}

[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.25rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  font-size: 0.80rem !important;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: var(--mg-text-muted) !important;
  margin-bottom: 8px;
}

/* Minimalist Navigation Pills inside Sidebar */
[data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] {
  gap: 6px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
  width: 100%;
  padding: 10px 14px;
  border-radius: 12px;
  border: 1px solid transparent;
  background: rgba(16, 29, 53, 0.30);
  transition: background 220ms var(--mg-ease), border-color 220ms var(--mg-ease), transform 220ms var(--mg-ease), color 220ms var(--mg-ease);
  cursor: pointer;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
  display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {
  font-family: 'Inter', sans-serif !important;
  font-size: 0.90rem !important;
  font-weight: 500 !important;
  color: var(--mg-text-secondary) !important;
  margin: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  background: rgba(23, 43, 77, 0.56);
  border-color: rgba(117, 184, 255, 0.22);
  transform: translateX(2px);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover p {
  color: var(--mg-text-primary) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background: linear-gradient(135deg, rgba(117, 184, 255, 0.18) 0%, rgba(139, 157, 255, 0.12) 100%);
  border-color: rgba(117, 184, 255, 0.42);
  box-shadow: 0 4px 18px rgba(117, 184, 255, 0.12), inset 2px 0 0 #75B8FF;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
  color: var(--mg-text-primary) !important;
  font-weight: 600 !important;
}

/* Layered Midnight Glass Surfaces */
.mg-brand-hero {
  background: linear-gradient(135deg, rgba(16, 29, 53, 0.72) 0%, rgba(23, 43, 77, 0.46) 100%);
  backdrop-filter: blur(22px);
  -webkit-backdrop-filter: blur(22px);
  border: 1px solid rgba(255, 255, 255, 0.11);
  border-radius: 20px;
  padding: 22px 26px;
  margin-bottom: 18px;
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.07);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}

.mg-brand-eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #75B8FF;
  margin-bottom: 4px;
}

.mg-brand-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.75rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: #F4F7FF;
  margin: 0;
  line-height: 1.18;
}

.mg-brand-sub {
  font-size: 0.88rem;
  color: #A5B2C8;
  margin-top: 4px;
}

.mg-pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}

.mg-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.73rem;
  font-weight: 500;
  color: #F4F7FF;
  background: rgba(11, 20, 40, 0.72);
  border: 1px solid rgba(255, 255, 255, 0.11);
}

.mg-pill-blue {
  border-color: rgba(117, 184, 255, 0.36);
  color: #A8D4FF;
  background: rgba(117, 184, 255, 0.10);
}

.mg-pill-violet {
  border-color: rgba(167, 139, 250, 0.36);
  color: #D2C2FF;
  background: rgba(167, 139, 250, 0.10);
}

.mg-section-head {
  margin: 12px 0 16px 0;
}

.mg-section-eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.71rem;
  text-transform: uppercase;
  letter-spacing: 0.11em;
  color: #8B9DFF;
  margin-bottom: 4px;
}

.mg-section-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.38rem;
  font-weight: 600;
  color: #F4F7FF;
  letter-spacing: -0.02em;
  margin: 0;
}

.mg-section-desc {
  font-size: 0.88rem;
  color: #A5B2C8;
  margin-top: 4px;
}

.mg-glass-card {
  background: rgba(23, 43, 77, 0.48);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 18px;
  padding: 20px 22px;
  margin-bottom: 14px;
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  transition: transform 240ms var(--mg-ease), border-color 240ms var(--mg-ease), box-shadow 240ms var(--mg-ease);
}

.mg-glass-card:hover {
  transform: translateY(-2px);
  border-color: rgba(117, 184, 255, 0.24);
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.08);
}

.mg-glass-kpi {
  background: linear-gradient(160deg, rgba(23, 43, 77, 0.56) 0%, rgba(16, 29, 53, 0.48) 100%);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 18px;
  padding: 18px 20px;
  min-height: 126px;
  margin-bottom: 12px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.06);
  transition: transform 240ms var(--mg-ease), border-color 240ms var(--mg-ease), box-shadow 240ms var(--mg-ease);
}

.mg-glass-kpi:hover {
  transform: translateY(-2px);
  border-color: rgba(117, 184, 255, 0.28);
  box-shadow: 0 14px 34px rgba(0, 0, 0, 0.30), 0 0 24px rgba(117, 184, 255, 0.07);
}

.mg-kpi-top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
}

.mg-kpi-label {
  font-size: 0.78rem;
  font-weight: 500;
  letter-spacing: 0.03em;
  color: #A5B2C8;
}

.mg-kpi-prov {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.65rem;
  padding: 2px 7px;
  border-radius: 6px;
  background: rgba(11, 20, 40, 0.72);
  border: 1px solid rgba(255, 255, 255, 0.08);
  color: #6F809C;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  white-space: nowrap;
}

.mg-kpi-value {
  font-family: 'Inter', sans-serif;
  font-variant-numeric: tabular-nums;
  font-size: 1.52rem;
  font-weight: 600;
  color: #F4F7FF;
  letter-spacing: -0.02em;
  margin: 8px 0 6px 0;
  line-height: 1.2;
}

.mg-kpi-delta {
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  padding: 3px 8px;
  border-radius: 999px;
  width: fit-content;
}

.mg-kpi-sub {
  font-size: 0.74rem;
  color: #6F809C;
  margin-top: 4px;
}

.mg-kv-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  padding: 8px 0;
  border-bottom: 1px solid rgba(255, 255, 255, 0.06);
  font-size: 0.86rem;
}

.mg-kv-row:last-child {
  border-bottom: none;
  padding-bottom: 0;
}

.mg-kv-key {
  color: #A5B2C8;
  font-weight: 500;
  white-space: nowrap;
}

.mg-kv-val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.80rem;
  color: #F4F7FF;
  text-align: right;
  word-break: break-word;
}

.mg-verdict-card {
  background: linear-gradient(135deg, rgba(23, 43, 77, 0.62) 0%, rgba(16, 29, 53, 0.68) 100%);
  backdrop-filter: blur(20px);
  -webkit-backdrop-filter: blur(20px);
  border: 1px solid rgba(117, 184, 255, 0.28);
  border-left: 3px solid #75B8FF;
  border-radius: 18px;
  padding: 18px 22px;
  margin: 12px 0 18px 0;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.07);
}

.mg-verdict-meta {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #75B8FF;
  margin-bottom: 6px;
}

.mg-verdict-body {
  font-size: 0.94rem;
  color: #F4F7FF;
  line-height: 1.6;
}

.mg-prose-card {
  background: rgba(16, 29, 53, 0.74);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 18px;
  padding: 18px 20px;
  margin-bottom: 14px;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

.mg-prose-card.accent-blue { border-top: 2px solid rgba(117, 184, 255, 0.75); }
.mg-prose-card.accent-violet { border-top: 2px solid rgba(167, 139, 250, 0.75); }
.mg-prose-card.accent-periwinkle { border-top: 2px solid rgba(139, 157, 255, 0.75); }

.mg-prose-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.96rem;
  font-weight: 600;
  color: #F4F7FF;
  margin-bottom: 8px;
}

.mg-prose-body {
  font-size: 0.92rem;
  color: #E2E8F8;
  line-height: 1.65;
}

.mg-scope-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  padding: 10px 14px;
  margin: 6px 0 18px 0;
  background: rgba(11, 20, 40, 0.54);
  backdrop-filter: blur(14px);
  border: 1px solid rgba(255, 255, 255, 0.07);
  border-radius: 14px;
  font-size: 0.79rem;
  color: #A5B2C8;
}

/* Native Streamlit Metric Cards Fallback Styling */
[data-testid="stMetric"] {
  background: rgba(23, 43, 77, 0.48);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border: 1px solid var(--mg-glass-border);
  border-radius: 18px;
  padding: 16px 18px;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
  border-radius: 12px !important;
  font-family: 'Inter', sans-serif !important;
  font-weight: 500 !important;
  font-size: 0.88rem !important;
  padding: 0.55rem 1.05rem !important;
  transition: all 220ms var(--mg-ease) !important;
}

.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #75B8FF 0%, #8B9DFF 100%) !important;
  color: #080F20 !important;
  border: 1px solid rgba(255, 255, 255, 0.22) !important;
  font-weight: 600 !important;
  box-shadow: 0 6px 22px rgba(117, 184, 255, 0.25) !important;
}

.stButton > button[kind="primary"]:hover:not(:disabled) {
  transform: translateY(-1px);
  box-shadow: 0 10px 28px rgba(117, 184, 255, 0.38) !important;
  filter: brightness(1.06);
}

.stButton > button[kind="secondary"],
.stDownloadButton > button {
  background: rgba(23, 43, 77, 0.46) !important;
  backdrop-filter: blur(14px);
  color: #F4F7FF !important;
  border: 1px solid rgba(255, 255, 255, 0.12) !important;
}

.stButton > button[kind="secondary"]:hover:not(:disabled),
.stDownloadButton > button:hover:not(:disabled) {
  background: rgba(23, 43, 77, 0.72) !important;
  border-color: rgba(117, 184, 255, 0.44) !important;
  box-shadow: 0 6px 18px rgba(117, 184, 255, 0.14);
  transform: translateY(-1px);
}

.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible,
input:focus-visible,
textarea:focus-visible,
select:focus-visible {
  outline: 2px solid #75B8FF !important;
  outline-offset: 2px !important;
}

/* Dark Translucent Inputs */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
.stNumberInput input,
.stTextInput input,
.stTextArea textarea {
  background-color: rgba(11, 20, 40, 0.68) !important;
  border-color: rgba(255, 255, 255, 0.11) !important;
  border-radius: 12px !important;
  color: #F4F7FF !important;
  transition: border-color 220ms var(--mg-ease), box-shadow 220ms var(--mg-ease) !important;
}

[data-baseweb="select"] > div:focus-within,
[data-baseweb="input"] > div:focus-within,
[data-baseweb="textarea"] > div:focus-within,
.stTextArea textarea:focus {
  border-color: #75B8FF !important;
  box-shadow: 0 0 0 2px rgba(117, 184, 255, 0.28) !important;
}

input::placeholder,
textarea::placeholder {
  color: #6F809C !important;
}

/* Charts, Dataframes, Expanders & Alerts inside Glass Wrappers */
[data-testid="stPlotlyChart"] {
  background: rgba(16, 29, 53, 0.46);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border: 1px solid rgba(255, 255, 255, 0.09);
  border-radius: 18px;
  padding: 12px 14px 6px 14px;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.04);
}

[data-testid="stDataFrame"] {
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 16px;
  overflow: hidden;
  background: rgba(11, 20, 40, 0.62);
  box-shadow: 0 8px 26px rgba(0, 0, 0, 0.22);
}

[data-testid="stExpander"] {
  background: rgba(16, 29, 53, 0.52);
  backdrop-filter: blur(16px);
  border: 1px solid rgba(255, 255, 255, 0.09);
  border-radius: 16px;
}

[data-testid="stAlert"] {
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border-radius: 16px !important;
  border: 1px solid rgba(255, 255, 255, 0.10) !important;
}

[data-testid="stCodeBlock"], pre {
  background: rgba(11, 20, 40, 0.80) !important;
  border: 1px solid rgba(255, 255, 255, 0.09) !important;
  border-radius: 14px !important;
}

/* Modals & Overlays */
[data-testid="stModal"] [role="dialog"],
[data-baseweb="popover"] > div {
  background: rgba(11, 20, 40, 0.88) !important;
  backdrop-filter: blur(24px) !important;
  -webkit-backdrop-filter: blur(24px) !important;
  border: 1px solid rgba(255, 255, 255, 0.12) !important;
  border-radius: 16px !important;
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.45) !important;
  animation: mgModalEnter 220ms var(--mg-ease);
}

/* Responsive Adjustments */
@media (max-width: 900px) {
  .main .block-container {
    padding-top: 1.25rem;
    padding-left: 1rem;
    padding-right: 1rem;
  }
  .mg-brand-hero {
    padding: 16px 18px;
  }
  .mg-brand-title {
    font-size: 1.35rem;
  }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    transition-duration: 0.01ms !important;
  }
}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


def render_brand_header(active_page: str, db_name: str, is_synthetic: bool = False) -> None:
    """Render the Midnight Glass top masthead without changing main page title semantics."""
    db_pill_cls = "mg-pill mg-pill-violet" if is_synthetic else "mg-pill mg-pill-blue"
    db_label = f"SYNTHETIC · {db_name}" if is_synthetic else f"DB · {db_name}"
    html_block = (
        '<div class="mg-brand-hero">'
        '<div>'
        '<div class="mg-brand-eyebrow">ZEROTRACE // LLM ENERGY OPTIMISATION LAB</div>'
        '<h1 class="mg-brand-title">ZEROTRACE — LLM ENERGY OPTIMISATION LAB</h1>'
        '<div class="mg-brand-sub">Controlled FP16 vs 4-bit NF4 GPU energy, latency, VRAM, and summarisation quality telemetry.</div>'
        '</div>'
        '<div class="mg-pill-row">'
        f'<span class="mg-pill">VIEW · {_esc(active_page)}</span>'
        f'<span class="{db_pill_cls}">{_esc(db_label)}</span>'
        '<span class="mg-pill">NVML GPU-ONLY</span>'
        '</div>'
        '</div>'
    )
    st.markdown(html_block, unsafe_allow_html=True)


def render_section_header(title: str, eyebrow: str = "", description: str = "") -> None:
    eyebrow_html = f'<div class="mg-section-eyebrow">{_esc(eyebrow)}</div>' if eyebrow else ""
    desc_html = f'<div class="mg-section-desc">{_esc(description)}</div>' if description else ""
    st.markdown(
        f'<div class="mg-section-head">{eyebrow_html}<h2 class="mg-section-title">{_esc(title)}</h2>{desc_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str | None = None,
    delta_tone: str = "neutral",
    provenance: str | None = None,
    subtext: str | None = None,
) -> None:
    """Render a Midnight Glass KPI card with optional provenance tag and semantic delta badge."""
    prov_html = f'<span class="mg-kpi-prov">{_esc(provenance)}</span>' if provenance else ""
    delta_html = ""
    if delta:
        bg, border, fg = _DELTA_TONES.get(delta_tone, _DELTA_TONES["neutral"])
        delta_html = (
            f'<span class="mg-kpi-delta" style="background:{bg};border:1px solid {border};color:{fg};">'
            f'{_esc(delta)}</span>'
        )
    sub_html = f'<div class="mg-kpi-sub">{_esc(subtext)}</div>' if subtext else ""
    st.markdown(
        f'<div class="mg-glass-kpi">'
        f'<div class="mg-kpi-top"><span class="mg-kpi-label">{_esc(label)}</span>{prov_html}</div>'
        f'<div class="mg-kpi-value">{_esc(value)}</div>'
        f'<div>{delta_html}{sub_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_glass_panel(
    title: str,
    rows: Sequence[tuple[str, str]],
    eyebrow: str = "",
) -> None:
    """Render a layered glass key-value metadata panel."""
    eyebrow_html = f'<div class="mg-section-eyebrow">{_esc(eyebrow)}</div>' if eyebrow else ""
    rows_html = "".join(
        f'<div class="mg-kv-row"><span class="mg-kv-key">{_esc(k)}</span><span class="mg-kv-val">{_esc(v)}</span></div>'
        for k, v in rows
    )
    st.markdown(
        f'<div class="mg-glass-card">{eyebrow_html}<div class="mg-prose-title">{_esc(title)}</div>{rows_html}</div>',
        unsafe_allow_html=True,
    )


def render_verdict_card(verdict_text: str, tier_label: str, group_id: str) -> None:
    st.markdown(
        f'<div class="mg-verdict-card">'
        f'<div class="mg-verdict-meta">CONDITIONAL VERDICT · {_esc(tier_label)} · {_esc(group_id)}</div>'
        f'<div class="mg-verdict-body">{_esc(verdict_text)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_text_card(
    title: str,
    body: str,
    badges: Sequence[str] | None = None,
    accent: str = "blue",
) -> None:
    accent_cls = f"accent-{accent}" if accent in ("blue", "violet", "periwinkle") else "accent-blue"
    badges_html = ""
    if badges:
        pills = "".join(f'<span class="mg-pill">{_esc(b)}</span>' for b in badges)
        badges_html = f'<div class="mg-pill-row" style="margin-bottom:10px;">{pills}</div>'
    st.markdown(
        f'<div class="mg-prose-card {accent_cls}">'
        f'<div class="mg-prose-title">{_esc(title)}</div>'
        f'{badges_html}'
        f'<div class="mg-prose-body">{_esc(body)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def apply_midnight_plotly_theme(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
) -> go.Figure:
    """Apply unified Midnight Glass styling, subtle gridlines, and dark tooltips to Plotly figures."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Space Grotesk, Inter, sans-serif", size=15, color="#F4F7FF"),
            x=0.0,
            xanchor="left",
            y=0.96,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#A5B2C8"),
        height=height,
        margin=dict(l=14, r=14, t=54, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(11, 20, 40, 0.50)",
            bordercolor="rgba(255, 255, 255, 0.08)",
            borderwidth=1,
            font=dict(size=11, color="#F4F7FF"),
        ),
        hoverlabel=dict(
            bgcolor="rgba(11, 20, 40, 0.94)",
            bordercolor="rgba(117, 184, 255, 0.45)",
            font=dict(family="Inter, sans-serif", size=12, color="#F4F7FF"),
        ),
        transition=dict(duration=280, easing="cubic-out"),
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        title_font=dict(size=11, color="#A5B2C8"),
        tickfont=dict(size=11, color="#A5B2C8"),
        showgrid=False,
        zeroline=False,
        linecolor="rgba(255,255,255,0.08)",
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        title_font=dict(size=11, color="#A5B2C8"),
        tickfont=dict(size=11, color="#A5B2C8"),
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.08)",
    )
    return fig
