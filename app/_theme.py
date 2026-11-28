"""The visual layer: one CSS injection, applied by ``page_setup``.

Design decisions, so nobody has to guess later:

* **White with two accents, not white alone.** Deep blue (#1e40af) carries
  structure and the default advisor; amber (#d97706) is the single warm accent
  for the thing that matters on each screen. Two colours is enough to look
  designed and few enough to stay calm.
* **Fira Sans / Fira Code**, not the default UI sans. A tuning tool is a data
  instrument, so numbers are set in a mono face and labels in its sibling. It
  reads as deliberate rather than as a framework default.
* **Motion is short and only on state change** -- 160-220ms, entrance on first
  paint, lift on hover, press on click. Anything longer feels like decoration.
  Everything is disabled under ``prefers-reduced-motion``.
"""

from __future__ import annotations

import streamlit as st

FONTS = (
    "https://fonts.googleapis.com/css2"
    "?family=Fira+Code:wght@400;500;600"
    "&family=Fira+Sans:wght@300;400;500;600;700&display=swap"
)

_RULES = """

:root {
  --hp-primary: #1e40af;
  --hp-primary-soft: #eff4ff;
  --hp-accent: #d97706;
  --hp-accent-soft: #fef6e7;
  --hp-ink: #0f172a;
  --hp-body: #475569;
  --hp-muted: #94a3b8;
  --hp-border: #e2e8f0;
  --hp-card: #ffffff;
  --hp-surface: #f8fafc;
  --hp-radius: 10px;
  --hp-ease: cubic-bezier(.2,.7,.3,1);
}

html, body, [class*="st-"], .stMarkdown, button, input, select, textarea {
  font-family: 'Fira Sans', system-ui, -apple-system, sans-serif;
}
code, kbd, pre, .stCode, [data-testid="stMetricValue"], .hp-num {
  font-family: 'Fira Code', ui-monospace, monospace;
  font-feature-settings: 'tnum' 1;
}
/* Streamlit renders its chevrons and icons as ligatures in a Material font.
   The blanket font rule above would turn those into literal words like
   "arrow_right", so hand the icon font back. */
[data-testid="stIconMaterial"], .material-icons, .material-icons-outlined,
span[data-testid*="Icon"], [class*="material-symbols"] {
  font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}

/* ---- type scale ---- */
h1, h2, h3 { color: var(--hp-ink); letter-spacing: -0.015em; font-weight: 600; }
h1 { font-size: 2.1rem; line-height: 1.15; }
h2 { font-size: 1.35rem; margin-top: 2rem; }
h3 { font-size: 1.05rem; }
p, li, .stMarkdown { color: var(--hp-body); line-height: 1.62; }

/* ---- page frame ---- */
.stApp { background: var(--hp-card); }
.block-container { padding-top: 2.4rem; max-width: 1260px; }

/* an amber hairline across the very top: one warm note, nothing more */
.stApp::before {
  content: ""; position: fixed; inset: 0 0 auto 0; height: 3px; z-index: 999;
  background: linear-gradient(90deg, var(--hp-primary) 0%, var(--hp-accent) 100%);
}

/* ---- sidebar ---- */
[data-testid="stSidebar"] {
  background: var(--hp-surface);
  border-right: 1px solid var(--hp-border);
}
[data-testid="stSidebar"] .stMarkdown { font-size: 0.86rem; }

/* ---- entrance: content settles in once, top-down ---- */
@keyframes hpRise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.block-container > div > div > div > [data-testid="stVerticalBlock"] > div {
  animation: hpRise .34s var(--hp-ease) both;
}
.block-container > div > div > div > [data-testid="stVerticalBlock"] > div:nth-child(1) { animation-delay: .02s; }
.block-container > div > div > div > [data-testid="stVerticalBlock"] > div:nth-child(2) { animation-delay: .06s; }
.block-container > div > div > div > [data-testid="stVerticalBlock"] > div:nth-child(3) { animation-delay: .10s; }
.block-container > div > div > div > [data-testid="stVerticalBlock"] > div:nth-child(4) { animation-delay: .14s; }

/* ---- tabs: a real tab bar, with a sliding underline ---- */
.stTabs [data-baseweb="tab-list"] {
  gap: 2px; border-bottom: 1px solid var(--hp-border); padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
  height: 42px; padding: 0 18px; background: transparent; border-radius: 8px 8px 0 0;
  color: var(--hp-body); font-weight: 500; transition: background .16s var(--hp-ease), color .16s var(--hp-ease);
}
.stTabs [data-baseweb="tab"]:hover { background: var(--hp-primary-soft); color: var(--hp-primary); }
.stTabs [aria-selected="true"] { color: var(--hp-primary); font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] {
  background: var(--hp-primary); height: 2.5px; transition: all .22s var(--hp-ease);
}

/* ---- buttons ---- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: var(--hp-radius); border: 1px solid var(--hp-border);
  padding: .5rem 1.05rem; font-weight: 500; color: var(--hp-ink); background: var(--hp-card);
  transition: transform .14s var(--hp-ease), box-shadow .16s var(--hp-ease),
              border-color .16s var(--hp-ease), background .16s var(--hp-ease);
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
  border-color: var(--hp-primary); color: var(--hp-primary); background: var(--hp-primary-soft);
  transform: translateY(-1px); box-shadow: 0 4px 14px rgba(30,64,175,.12);
}
.stButton > button:active, .stFormSubmitButton > button:active {
  transform: translateY(0) scale(.985); box-shadow: none;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: var(--hp-primary); border-color: var(--hp-primary); color: #fff;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  background: #1b3a9e; color: #fff; box-shadow: 0 6px 18px rgba(30,64,175,.26);
}
/* Streamlit wraps the label in its own element, which carries its own colour. */
.stButton > button[kind="primary"] *, .stFormSubmitButton > button[kind="primary"] * {
  color: #fff !important;
}
button:focus-visible, a:focus-visible, [role="tab"]:focus-visible {
  outline: 2px solid var(--hp-primary); outline-offset: 2px;
}

/* ---- metrics as cards, amber rule on the left ---- */
[data-testid="stMetric"] {
  background: var(--hp-card); border: 1px solid var(--hp-border);
  border-left: 3px solid var(--hp-accent);
  border-radius: var(--hp-radius); padding: 14px 16px;
  transition: box-shadow .18s var(--hp-ease), transform .18s var(--hp-ease);
}
[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(15,23,42,.07); }
[data-testid="stMetricLabel"] {
  color: var(--hp-muted); font-size: .76rem; text-transform: uppercase; letter-spacing: .06em;
}
[data-testid="stMetricValue"] { color: var(--hp-ink); font-size: 1.7rem; font-weight: 500; }

/* ---- containers, expanders, tables ---- */
[data-testid="stExpander"] {
  border: 1px solid var(--hp-border); border-radius: var(--hp-radius); background: var(--hp-card);
  transition: border-color .16s var(--hp-ease);
}
[data-testid="stExpander"]:hover { border-color: #cbd5e1; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--hp-border); border-radius: var(--hp-radius); overflow: hidden;
}
thead tr th {
  background: var(--hp-surface) !important; color: var(--hp-muted) !important;
  text-transform: uppercase; font-size: .74rem; letter-spacing: .05em; font-weight: 600;
}
tbody tr { transition: background .12s var(--hp-ease); }
tbody tr:hover { background: var(--hp-primary-soft); }

/* ---- inputs ---- */
[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {
  border-radius: 8px; border-color: var(--hp-border);
  transition: border-color .16s var(--hp-ease), box-shadow .16s var(--hp-ease);
}
[data-baseweb="select"] > div:hover, .stTextInput input:hover { border-color: #cbd5e1; }
[data-baseweb="select"] > div:focus-within, .stTextInput input:focus {
  border-color: var(--hp-primary); box-shadow: 0 0 0 3px rgba(30,64,175,.12);
}
.stSlider [data-baseweb="slider"] [role="slider"] { transition: transform .14s var(--hp-ease); }
.stSlider [data-baseweb="slider"] [role="slider"]:hover { transform: scale(1.12); }

/* ---- progress + status ---- */
.stProgress > div > div > div { background: linear-gradient(90deg, var(--hp-primary), var(--hp-accent)); }

/* ---- small helpers used by the pages ---- */
.hp-eyebrow {
  display: inline-block; font-family: 'Fira Code', monospace; font-size: .72rem;
  text-transform: uppercase; letter-spacing: .1em; color: var(--hp-accent);
  background: var(--hp-accent-soft); padding: 4px 10px; border-radius: 999px; margin-bottom: .6rem;
}
.hp-lede { font-size: 1.02rem; color: var(--hp-body); max-width: 68ch; }
hr { border-color: var(--hp-border); }

/* ---- respect the OS setting ---- */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: .001ms !important; animation-iteration-count: 1 !important;
    transition-duration: .001ms !important;
  }
}
</style>
"""

CSS = "<style>\n@import url('" + FONTS + "');\n" + _RULES


def inject() -> None:
    """Apply the stylesheet. Safe to call on every page."""
    st.markdown(CSS, unsafe_allow_html=True)


def eyebrow(text: str) -> None:
    """A small amber label above a heading."""
    st.markdown(f'<span class="hp-eyebrow">{text}</span>', unsafe_allow_html=True)
