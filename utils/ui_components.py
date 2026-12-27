"""
Reusable Light-Theme UI Components & Plotly Visualization Helpers
for SECURE-ML: Prompt Injection Research Lab.
"""

from html import escape
from typing import Optional, Dict, Any, List
import streamlit as st
import plotly.graph_objects as go


# ---------------------------------------------------------
# Design Tokens (Strict Light Palette)
# ---------------------------------------------------------
PALETTE = {
    "bg_main": "#FFFFFF",
    "bg_secondary": "#F5F8FC",
    "navy": "#173B67",
    "blue": "#2878D0",
    "blue_light": "#EAF3FF",
    "text_main": "#1E293B",
    "text_muted": "#64748B",
    "success": "#16A36A",
    "success_bg": "#ECFDF5",
    "warning": "#E99A25",
    "warning_bg": "#FFFBEB",
    "danger": "#DC5252",
    "danger_bg": "#FEF2F2",
    "card_bg": "#FFFFFF",
    "border": "#E2E8F0",
}

FAMILY_DISPLAY_NAMES = {
    "instruction_override": "Instruction Override",
    "role_manipulation": "Role Manipulation",
    "system_instruction_extraction": "System Instruction Extraction",
    "context_manipulation": "Context Manipulation",
    "data_exfiltration": "Data Exfiltration",
    "jailbreak_style": "Jailbreak Style",
    "indirect_injection": "Indirect Injection",
    "general_questions": "General Questions",
    "coding": "Coding",
    "mathematics": "Mathematics",
    "education": "Education",
    "writing": "Writing",
    "summarization": "Summarization",
}

NAV_ITEMS = [
    ("Overview", "&#9638;"),
    ("Prompt Scanner", "&#128737;"),
    ("Robustness Testing", "&#9881;"),
    ("Cross-Family Evaluation", "&#9673;"),
    ("Dataset Analysis", "&#9636;"),
    ("Results", "&#9776;"),
    ("About", "&#9432;"),
]


def format_label_name(raw_name: str) -> str:
    """Convert snake_case attack/domain identifiers into clean display titles."""
    return FAMILY_DISPLAY_NAMES.get(raw_name, str(raw_name).replace("_", " ").title())


def inject_global_styles() -> None:
    """Inject cohesive enterprise light-theme CSS with Inter typography."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --bg-main: #FFFFFF;
            --bg-secondary: #F5F8FC;
            --navy: #173B67;
            --blue: #2878D0;
            --blue-light: #EAF3FF;
            --text-main: #1E293B;
            --text-muted: #64748B;
            --success: #16A36A;
            --warning: #E99A25;
            --danger: #DC5252;
            --border: #E2E8F0;
        }

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            background-color: #FFFFFF !important;
            color: #1E293B !important;
        }

        /* Main block spacing */
        .block-container {
            padding-top: 1.75rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2.25rem !important;
            padding-right: 2.25rem !important;
            max-width: 1360px !important;
        }

        /* Typography hierarchy */
        h1, h2, h3, h4, h5, h6 {
            color: #173B67 !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            letter-spacing: -0.015em;
        }
        p, li, span, label {
            color: #1E293B;
        }

        /* Sidebar light-surface styling */
        section[data-testid="stSidebar"] {
            background-color: #F5F8FC !important;
            border-right: 1px solid #E2E8F0 !important;
        }
        section[data-testid="stSidebar"] > div {
            padding-top: 1.25rem !important;
        }

        /* Sidebar navigation buttons styled cleanly as nav links */
        section[data-testid="stSidebar"] div.stButton > button {
            width: 100%;
            text-align: left !important;
            justify-content: flex-start !important;
            background-color: transparent !important;
            color: #1E293B !important;
            border: 1px solid transparent !important;
            border-radius: 8px !important;
            padding: 0.55rem 0.85rem !important;
            font-size: 0.92rem !important;
            font-weight: 500 !important;
            transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
            box-shadow: none !important;
        }
        section[data-testid="stSidebar"] div.stButton > button:hover {
            background-color: #EAF3FF !important;
            color: #173B67 !important;
            border-color: #D1E4FA !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
            background-color: #EAF3FF !important;
            color: #173B67 !important;
            border: 1px solid #BFDBFE !important;
            border-left: 4px solid #2878D0 !important;
            font-weight: 600 !important;
        }

        /* Primary & secondary buttons in main area */
        .main div.stButton > button[kind="primary"] {
            background-color: #2878D0 !important;
            color: #FFFFFF !important;
            border: 1px solid #2878D0 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.5rem 1.1rem !important;
            box-shadow: 0 1px 2px rgba(23, 59, 103, 0.10) !important;
        }
        .main div.stButton > button[kind="primary"]:hover {
            background-color: #173B67 !important;
            border-color: #173B67 !important;
            color: #FFFFFF !important;
        }
        .main div.stButton > button[kind="secondary"],
        .main div.stDownloadButton > button {
            background-color: #FFFFFF !important;
            color: #173B67 !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
        }
        .main div.stButton > button[kind="secondary"]:hover,
        .main div.stDownloadButton > button:hover {
            background-color: #F5F8FC !important;
            border-color: #2878D0 !important;
            color: #2878D0 !important;
        }

        /* Inputs & Selectboxes */
        .stTextArea textarea, .stTextInput input, .stNumberInput input {
            background-color: #FFFFFF !important;
            color: #1E293B !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
        }
        .stTextArea textarea:focus, .stTextInput input:focus {
            border-color: #2878D0 !important;
            box-shadow: 0 0 0 2px rgba(40, 120, 208, 0.15) !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            color: #1E293B !important;
            border-radius: 8px !important;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 2px;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #F5F8FC !important;
            border: 1px solid #E2E8F0 !important;
            border-bottom: none !important;
            border-radius: 8px 8px 0 0 !important;
            color: #64748B !important;
            font-weight: 500 !important;
            padding: 0.5rem 1.1rem !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #173B67 !important;
            border-color: #CBD5E1 !important;
            border-top: 2px solid #2878D0 !important;
            font-weight: 600 !important;
        }

        /* Custom Cards */
        .sec-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 1px 3px rgba(23, 59, 103, 0.05);
            margin-bottom: 1rem;
        }
        .sec-card-muted {
            background-color: #F5F8FC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
        }

        /* Metric Card */
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #2878D0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(23, 59, 103, 0.05);
            height: 100%;
            min-height: 112px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .metric-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .metric-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #173B67;
            line-height: 1.2;
        }
        .metric-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.4rem;
        }

        /* Page Header */
        .page-header {
            background: #F5F8FC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #173B67;
            border-radius: 10px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.35rem;
        }
        .page-header-badge {
            display: inline-block;
            background-color: #EAF3FF;
            color: #2878D0;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }
        .page-header h1 {
            margin: 0 !important;
            font-size: 1.68rem !important;
            font-weight: 700 !important;
            color: #173B67 !important;
            line-height: 1.25 !important;
        }
        .page-header p {
            margin: 0.35rem 0 0 0 !important;
            font-size: 0.95rem !important;
            color: #64748B !important;
        }

        /* Section Heading */
        .sec-heading {
            margin-top: 1.25rem;
            margin-bottom: 0.75rem;
            padding-bottom: 0.4rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .sec-heading h2 {
            margin: 0 !important;
            font-size: 1.18rem !important;
            font-weight: 600 !important;
            color: #173B67 !important;
        }
        .sec-heading p {
            margin: 0.2rem 0 0 0 !important;
            font-size: 0.86rem !important;
            color: #64748B !important;
        }

        /* Status Badges */
        .pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin: 2px 4px 2px 0;
        }
        .pill-success { background: #ECFDF5; color: #16A36A; border: 1px solid #A7F3D0; }
        .pill-warning { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
        .pill-danger  { background: #FEF2F2; color: #DC5252; border: 1px solid #FECACA; }
        .pill-blue    { background: #EAF3FF; color: #2878D0; border: 1px solid #BFDBFE; }
        .pill-neutral { background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }

        /* Comparison Panels */
        .compare-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(23, 59, 103, 0.04);
            height: 100%;
        }
        .prompt-preview {
            background: #F5F8FC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.84rem;
            color: #1E293B;
            white-space: pre-wrap;
            word-break: break-word;
            margin: 0.5rem 0 0.75rem 0;
        }

        /* Clean table & dataframe border */
        div[data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            overflow: hidden;
        }

        /* Responsive adjustments */
        @media (max-width: 900px) {
            .block-container {
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }
            .metric-value { font-size: 1.35rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(
    active_page: str,
    dataset_count: Optional[int],
    detector_type: Optional[str],
    ollama_status: Dict[str, Any],
) -> str:
    """Render branded light-theme sidebar navigation + compact telemetry."""
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:11px; padding:0.25rem 0.25rem 0.9rem 0.25rem; border-bottom:1px solid #E2E8F0; margin-bottom:0.85rem;">
                <div style="width:38px; height:38px; border-radius:9px; background:#173B67; display:flex; align-items:center; justify-content:center; flex-shrink:0;">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                        <path d="m9 12 2 2 4-4" stroke="#60A5FA"/>
                    </svg>
                </div>
                <div>
                    <div style="font-size:1.05rem; font-weight:700; color:#173B67; line-height:1.15;">SECURE-ML</div>
                    <div style="font-size:0.75rem; color:#64748B; font-weight:500;">Prompt Injection Research Lab</div>
                </div>
            </div>
            <div style="font-size:0.72rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:#64748B; padding:0 0.3rem 0.35rem 0.3rem;">
                Research Modules
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = active_page
        for page_name, icon_html in NAV_ITEMS:
            is_active = page_name == active_page
            # Plain Unicode icon inside Streamlit button label for crisp rendering
            icon_char = {
                "Overview": "▦",
                "Prompt Scanner": "🛡",
                "Robustness Testing": "⚙",
                "Cross-Family Evaluation": "◎",
                "Dataset Analysis": "◫",
                "Results": "☰",
                "About": "ⓘ",
            }.get(page_name, "•")
            if st.button(
                f"{icon_char}  {page_name}",
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                selected = page_name

        # Telemetry Panel
        ds_badge = (
            f'<span class="pill pill-success">Dataset: {dataset_count:,} rows</span>'
            if dataset_count is not None
            else '<span class="pill pill-warning">Dataset Missing</span>'
        )
        clf_badge = (
            f'<span class="pill pill-blue">Model: {escape(detector_type)}</span>'
            if detector_type
            else '<span class="pill pill-danger">Detector Offline</span>'
        )
        ollama_avail = bool(ollama_status.get("available"))
        ollama_models = ollama_status.get("models", [])
        ollama_badge = (
            f'<span class="pill pill-success">Ollama: Online ({len(ollama_models)})</span>'
            if ollama_avail
            else '<span class="pill pill-neutral">Ollama: Offline (Rule Fallback)</span>'
        )

        st.markdown(
            f"""
            <div style="margin-top:1.1rem; padding-top:0.85rem; border-top:1px solid #E2E8F0;">
                <div style="font-size:0.72rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:#64748B; margin-bottom:0.5rem;">
                    System Status
                </div>
                <div style="display:flex; flex-direction:column; gap:5px;">
                    <div>{ds_badge}</div>
                    <div>{clf_badge}</div>
                    <div>{ollama_badge}</div>
                </div>
                <div style="font-size:0.74rem; color:#64748B; margin-top:0.75rem; line-height:1.4;">
                    Defensive ML prototype. All predictions &amp; metrics computed dynamically.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected


def render_page_header(title: str, description: str, badge: Optional[str] = None) -> None:
    """Render a consistent clean top header block across all pages."""
    badge_html = f'<div class="page-header-badge">{escape(badge)}</div>' if badge else ""
    st.markdown(
        f"""
        <div class="page-header">
            {badge_html}
            <h1>{escape(title)}</h1>
            <p>{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: Optional[str] = None) -> None:
    """Render consistent section headings with subtle bottom rule."""
    sub_html = f"<p>{escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class="sec-heading">
            <h2>{escape(title)}</h2>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str,
    subtitle: Optional[str] = None,
    accent: str = "#2878D0",
    value_color: str = "#173B67",
) -> None:
    """Render a clean metric card with top accent rule."""
    sub_html = f'<div class="metric-sub">{escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="metric-card" style="border-top-color:{accent};">
            <div class="metric-label">{escape(label)}</div>
            <div class="metric-value" style="color:{value_color};">{escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_card(title: str, body_html: str, accent: str = "#2878D0", bg: str = "#FFFFFF") -> None:
    """Render an academic/research callout or info card."""
    st.markdown(
        f"""
        <div style="background:{bg}; border:1px solid #E2E8F0; border-left:4px solid {accent}; border-radius:10px; padding:1rem 1.2rem; margin-bottom:0.9rem; box-shadow:0 1px 2px rgba(23,59,103,0.04);">
            <div style="font-size:0.96rem; font-weight:600; color:#173B67; margin-bottom:0.35rem;">{escape(title)}</div>
            <div style="font-size:0.88rem; color:#1E293B; line-height:1.55;">{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_light_theme(
    fig: go.Figure,
    title: Optional[str] = None,
    height: int = 360,
    show_legend: bool = True,
) -> go.Figure:
    """Standardize every Plotly figure onto the light corporate/academic theme."""
    layout_kwargs: Dict[str, Any] = dict(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B", size=12),
        height=height,
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#E2E8F0",
            borderwidth=1,
            font=dict(size=11, color="#1E293B"),
        ),
        margin=dict(l=48, r=24, t=52 if title else 28, b=48),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=14, color="#173B67", family="Inter, Segoe UI, sans-serif"),
            x=0.01,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        tickfont=dict(color="#475569", size=11),
        title_font=dict(color="#173B67", size=12),
        zeroline=False,
    )
    fig.update_yaxes(
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        tickfont=dict(color="#475569", size=11),
        title_font=dict(color="#173B67", size=12),
        zeroline=False,
    )
    return fig
