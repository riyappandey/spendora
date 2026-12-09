"""Spendora design system: palette constants and accessible glassmorphism CSS."""

from __future__ import annotations

import streamlit as st

PALETTE: dict[str, str] = {
    "bg": "#09090F",
    "surface": "#151520",
    "surface_glass": "rgba(21, 21, 32, 0.78)",
    "primary": "#7C3AED",
    "neon_violet": "#A855F7",
    "lavender": "#C4B5FD",
    "text": "#FFFFFF",
    "muted": "#A1A1AA",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#FB7185",
    "border": "rgba(196, 181, 253, 0.16)",
}

_STATIC_CSS = """
<style>
:root {
    --sp-bg: #09090F;
    --sp-surface: #151520;
    --sp-glass: rgba(21, 21, 32, 0.78);
    --sp-primary: #7C3AED;
    --sp-violet: #A855F7;
    --sp-lavender: #C4B5FD;
    --sp-text: #FFFFFF;
    --sp-muted: #A1A1AA;
    --sp-success: #10B981;
    --sp-warning: #F59E0B;
    --sp-danger: #FB7185;
    --sp-border: rgba(196, 181, 253, 0.16);
}

html, body, [class*="css"], .stApp {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, "Helvetica Neue", Arial, sans-serif;
    background-color: var(--sp-bg);
    color: var(--sp-text);
}

/* Main container spacing */
.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #0E0E17;
    border-right: 1px solid var(--sp-border);
}

/* Touch targets & visible keyboard focus outlines */
button,
[role="button"],
a,
input,
select,
textarea,
summary,
[data-baseweb="select"] > div {
    min-height: 44px;
}

button:focus-visible,
[role="button"]:focus-visible,
a:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
summary:focus-visible,
[tabindex]:focus-visible {
    outline: 2px solid var(--sp-lavender) !important;
    outline-offset: 2px !important;
    box-shadow: 0 0 0 4px rgba(124, 58, 237, 0.28) !important;
}

/* Primary buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #7C3AED 0%, #6D28D9 100%);
    color: #FFFFFF;
    border: 1px solid rgba(196, 181, 253, 0.35);
    border-radius: 12px;
    font-weight: 600;
    transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    border-color: var(--sp-lavender);
    box-shadow: 0 6px 20px rgba(124, 58, 237, 0.35);
}

.stButton > button[kind="secondary"] {
    background-color: var(--sp-surface);
    color: var(--sp-text);
    border: 1px solid var(--sp-border);
    border-radius: 12px;
    font-weight: 500;
    transition: transform 180ms ease, border-color 180ms ease;
}

.stButton > button[kind="secondary"]:hover {
    transform: translateY(-1px);
    border-color: rgba(168, 85, 247, 0.5);
}

/* Hero area with subtle purple ambient radial glow */
.spendora-hero {
    background: radial-gradient(ellipse at top left, rgba(124, 58, 237, 0.14), rgba(21, 21, 32, 0.65) 55%), var(--sp-glass);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--sp-border);
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
}

.spendora-h1 {
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.25;
    margin: 0 0 0.35rem 0;
    color: var(--sp-text);
    letter-spacing: -0.02em;
}

.spendora-subtitle {
    font-size: 0.98rem;
    color: var(--sp-muted);
    margin: 0;
    line-height: 1.5;
}

/* Responsive 4 -> 2 -> 1 KPI grid */
.spendora-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.25rem;
}

@media (max-width: 1023px) {
    .spendora-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 639px) {
    .spendora-kpi-grid {
        grid-template-columns: 1fr;
    }
}

.spendora-card {
    background: var(--sp-glass);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--sp-border);
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.28);
    transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
}

.spendora-card:hover {
    transform: translateY(-2px);
    border-color: rgba(168, 85, 247, 0.45);
    box-shadow: 0 10px 28px rgba(124, 58, 237, 0.16);
}

.spendora-kpi-label {
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--sp-muted);
    margin-bottom: 0.4rem;
}

.spendora-kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--sp-text);
    line-height: 1.2;
    margin-bottom: 0.35rem;
}

.spendora-kpi-delta {
    font-size: 0.85rem;
    color: var(--sp-lavender);
    line-height: 1.35;
}

/* Badges with icon + label (never color alone) */
.spendora-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    border: 1px solid transparent;
}

.badge-critical {
    background: rgba(251, 113, 133, 0.16);
    color: #FDA4AF;
    border-color: rgba(251, 113, 133, 0.45);
}

.badge-high {
    background: rgba(245, 158, 11, 0.16);
    color: #FCD34D;
    border-color: rgba(245, 158, 11, 0.45);
}

.badge-elevated {
    background: rgba(168, 85, 247, 0.18);
    color: #D8B4FE;
    border-color: rgba(168, 85, 247, 0.45);
}

.badge-ok {
    background: rgba(16, 185, 129, 0.16);
    color: #6EE7B7;
    border-color: rgba(16, 185, 129, 0.42);
}

.badge-muted {
    background: rgba(161, 161, 170, 0.14);
    color: #D4D4D8;
    border-color: rgba(161, 161, 170, 0.32);
}

/* Empty state card */
.spendora-empty {
    background: radial-gradient(circle at top center, rgba(124, 58, 237, 0.12), transparent 65%), var(--sp-glass);
    border: 1px dashed rgba(196, 181, 253, 0.32);
    border-radius: 16px;
    padding: 2.25rem 1.5rem;
    text-align: center;
    margin: 1rem 0;
}

.spendora-empty h2 {
    font-size: 1.25rem;
    margin: 0 0 0.5rem 0;
    color: var(--sp-text);
}

.spendora-empty p {
    color: var(--sp-muted);
    max-width: 560px;
    margin: 0 auto;
    line-height: 1.5;
}

/* Table horizontal scroll responsiveness */
div[data-testid="stDataFrame"] {
    overflow-x: auto;
    border-radius: 12px;
    border: 1px solid var(--sp-border);
}

/* Respect prefers-reduced-motion */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition: none !important;
        animation: none !important;
    }
    .spendora-card:hover,
    .stButton > button:hover {
        transform: none !important;
    }
}
</style>
"""


def inject_theme() -> None:
    """Inject Spendora's static dark glassmorphism CSS into the active Streamlit page."""
    st.markdown(_STATIC_CSS, unsafe_allow_html=True)
