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
  /* modular type scale: 12 14 16 18 24 32 */
  --hp-t-xs: .75rem; --hp-t-sm: .875rem; --hp-t-md: 1rem;
  --hp-t-lg: 1.125rem; --hp-t-xl: 1.5rem; --hp-t-2xl: 2rem;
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
h1, h2, h3, h4 {
  color: var(--hp-ink); letter-spacing: -0.015em; font-weight: 600;
  text-wrap: balance; max-inline-size: 34ch;
}
h1 { font-size: var(--hp-t-2xl); line-height: 1.15; }
h2 { font-size: var(--hp-t-xl); margin-top: 2rem; }
h3 { font-size: var(--hp-t-lg); }
h4 { font-size: var(--hp-t-md); }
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

/* ================= top navigation ================= */
[data-testid="stHeader"] {
  background: rgba(255,255,255,.86) !important;
  backdrop-filter: saturate(180%) blur(14px);
  border-bottom: 1px solid var(--hp-border);
  height: 60px;
}
[data-testid="stHeader"]::after {
  content: "HyperPilot";
  /* Streamlit puts the button that opens the sidebar at the very top left.
     The wordmark used to sit on top of it, so the Ask-about-this-page panel
     was there the whole time and effectively unreachable. Start right of it. */
  position: absolute; left: 62px; top: 50%; transform: translateY(-50%);
  font-weight: 700; font-size: 1.05rem; letter-spacing: -0.02em; color: var(--hp-ink);
  pointer-events: none;
}
/* and make that button look like something worth pressing */
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] {
  z-index: 1000000;
  border: 1px solid var(--hp-border); border-radius: 9px;
  background: var(--hp-primary-soft);
  color: var(--hp-primary) !important;
  transition: background .16s var(--hp-ease), border-color .16s var(--hp-ease);
}
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebarCollapsedControl"]:hover {
  background: var(--hp-primary); border-color: var(--hp-primary);
}
[data-testid="stExpandSidebarButton"]:hover svg,
[data-testid="stExpandSidebarButton"]:hover span,
[data-testid="stSidebarCollapsedControl"]:hover svg,
[data-testid="stSidebarCollapsedControl"]:hover span { color: #fff !important; fill: #fff !important; }
[data-testid="stTopNav"] { gap: 4px; margin-left: 186px; }
[data-testid="stTopNavLink"] {
  border-radius: 8px; padding: 7px 14px !important; font-weight: 500; font-size: .92rem;
  color: var(--hp-body) !important; position: relative;
  transition: color .16s var(--hp-ease), background .16s var(--hp-ease);
}
[data-testid="stTopNavLink"]:hover { background: var(--hp-primary-soft); color: var(--hp-primary) !important; }
[data-testid="stTopNavLink"][aria-current="page"] {
  color: var(--hp-primary) !important; background: var(--hp-primary-soft); font-weight: 600;
}
[data-testid="stTopNavLink"][aria-current="page"]::after {
  content: ""; position: absolute; left: 14px; right: 14px; bottom: -11px;
  height: 2px; background: var(--hp-primary); border-radius: 2px;
}

/* ================= hero ================= */
.hp-hero {
  position: relative; overflow: hidden;
  border: 1px solid var(--hp-border); border-radius: 18px;
  padding: 46px 44px 40px;
  background:
    radial-gradient(900px 300px at 12% -40%, rgba(30,64,175,.10), transparent 70%),
    radial-gradient(700px 260px at 92% -10%, rgba(217,119,6,.12), transparent 70%),
    var(--hp-card);
  margin-bottom: 30px;
}
.hp-hero h1 {
  font-size: clamp(2rem, 4.2vw, 3rem); line-height: 1.05;
  margin: .35rem 0 .7rem; letter-spacing: -0.03em;
  max-inline-size: 20ch; text-wrap: balance;
}
.hp-hero h1 em { font-style: normal; color: var(--hp-primary); }
.hp-hero p { font-size: 1.06rem; max-width: 60ch; margin: 0; }
.hp-hero .hp-rule {
  width: 54px; height: 3px; border-radius: 2px; margin-bottom: 18px;
  background: linear-gradient(90deg, var(--hp-primary), var(--hp-accent));
}

/* ================= stat strip ================= */
.hp-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin: 6px 0 30px; }
.hp-stat {
  background: var(--hp-card); border: 1px solid var(--hp-border); border-radius: 12px;
  padding: 16px 18px; transition: transform .18s var(--hp-ease), box-shadow .18s var(--hp-ease),
              border-color .18s var(--hp-ease);
}
.hp-stat:hover { transform: translateY(-3px); box-shadow: 0 10px 26px rgba(15,23,42,.08); border-color: #cbd5e1; }
.hp-stat .k {
  font-family: 'Fira Code', monospace; font-size: 1.55rem; font-weight: 500;
  color: var(--hp-ink); line-height: 1.1;
}
.hp-stat .k.accent { color: var(--hp-accent); }
.hp-stat .v {
  font-size: .78rem; color: var(--hp-muted); text-transform: uppercase;
  letter-spacing: .06em; margin-top: 4px;
}

/* ================= section headers ================= */
.hp-section { display: flex; align-items: baseline; gap: 12px; margin: 2.2rem 0 .4rem; }
.hp-section h2 { margin: 0; }
.hp-section .n {
  font-family: 'Fira Code', monospace; font-size: .8rem; color: var(--hp-accent);
  border: 1px solid var(--hp-accent); border-radius: 6px; padding: 1px 7px;
}

/* the sidebar is collapsed by default now; keep it usable if opened */
[data-testid="stSidebar"] { border-right: 1px solid var(--hp-border); }

/* ================= verdict banner ================= */
.hp-verdict {
  border: 1px solid var(--hp-border); border-left: 4px solid var(--hp-accent);
  border-radius: 14px; padding: 24px 28px; margin: 8px 0 26px;
  background: linear-gradient(100deg, var(--hp-accent-soft) 0%, var(--hp-card) 55%);
}
.hp-verdict .big {
  font-family: 'Fira Code', monospace; font-size: 2.3rem; font-weight: 500;
  color: var(--hp-ink); line-height: 1.05; letter-spacing: -.02em;
}
.hp-verdict .sub { color: var(--hp-body); margin-top: 8px; font-size: 1rem; max-width: 70ch; }
.hp-verdict.flat { border-left-color: var(--hp-muted); background: var(--hp-surface); }

/* ================= plain card ================= */
.hp-card {
  background: var(--hp-card); border: 1px solid var(--hp-border);
  border-radius: 14px; padding: 20px 22px; height: 100%;
  transition: transform .18s var(--hp-ease), box-shadow .18s var(--hp-ease);
}
.hp-card:hover { transform: translateY(-2px); box-shadow: 0 8px 22px rgba(15,23,42,.07); }
.hp-card h4 { margin: 0 0 6px; font-size: .98rem; color: var(--hp-ink); }
.hp-card p { margin: 0; font-size: .9rem; color: var(--hp-body); }

/* ================= split bar ================= */
.hp-split { margin: 6px 0 20px; }
.hp-split .bar {
  display: flex; height: 34px; border-radius: 9px; overflow: hidden;
  border: 1px solid var(--hp-border);
}
.hp-split .seg {
  display: flex; align-items: center; justify-content: center;
  font-size: .76rem; font-weight: 600; letter-spacing: .03em; color: #fff;
  transition: flex .3s var(--hp-ease), filter .18s var(--hp-ease);
}
.hp-split .seg:hover { filter: brightness(1.08); }
.hp-split .seg.train { background: var(--hp-primary); flex: 60; }
.hp-split .seg.val { background: #5b82d8; flex: 20; }
.hp-split .seg.test { background: var(--hp-accent); flex: 20; }
.hp-split .legend {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 8px;
  font-size: .8rem; color: var(--hp-body);
}
.hp-split .legend b { color: var(--hp-ink); display: block; font-size: .82rem; }

/* ================= numbered steps ================= */
.hp-steps { display: grid; gap: 10px; margin: 4px 0 18px; }
.hp-step {
  display: flex; gap: 12px; align-items: flex-start;
  padding: 12px 14px; border: 1px solid var(--hp-border); border-radius: 11px; background: var(--hp-card);
  transition: border-color .18s var(--hp-ease), transform .18s var(--hp-ease);
}
.hp-step:hover { border-color: var(--hp-primary); transform: translateX(3px); }
.hp-step .i {
  flex: 0 0 24px; height: 24px; border-radius: 50%;
  background: var(--hp-primary-soft); color: var(--hp-primary);
  font-family: 'Fira Code', monospace; font-size: .75rem; font-weight: 600;
  display: flex; align-items: center; justify-content: center;
}
.hp-step .t { font-size: .9rem; color: var(--hp-body); line-height: 1.5; }
.hp-step .t b { color: var(--hp-ink); }

/* ================= bordered containers as panels ================= */
[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: 14px !important; border-color: var(--hp-border) !important;
  background: var(--hp-card);
}
[data-testid="stVerticalBlockBorderWrapper"] > div { padding: 2px; }

/* form labels: visible, consistent, never placeholder-only */
[data-testid="stWidgetLabel"] p {
  font-size: var(--hp-t-sm) !important; font-weight: 600 !important; color: var(--hp-ink) !important;
}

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


def hero(title_html: str, lede: str) -> None:
    """The landing block at the top of a page."""
    st.markdown(
        f'<div class="hp-hero"><div class="hp-rule"></div><h1>{title_html}</h1><p>{lede}</p></div>',
        unsafe_allow_html=True,
    )


def stats(items: list[tuple[str, str]], accent_first: bool = True) -> None:
    """A row of small key/label cards under the hero."""
    cells = "".join(
        f'<div class="hp-stat"><div class="k{" accent" if accent_first and i == 0 else ""}">{k}</div>'
        f'<div class="v">{v}</div></div>'
        for i, (k, v) in enumerate(items)
    )
    st.markdown(f'<div class="hp-stats">{cells}</div>', unsafe_allow_html=True)


def section(number: str, title: str) -> None:
    """A numbered section heading."""
    st.markdown(
        f'<div class="hp-section"><span class="n">{number}</span><h2>{title}</h2></div>',
        unsafe_allow_html=True,
    )


def verdict(headline: str, detail: str, *, flat: bool = False) -> None:
    """The one sentence a viewer should leave with."""
    klass = "hp-verdict flat" if flat else "hp-verdict"
    st.markdown(
        f'<div class="{klass}"><div class="big">{headline}</div><div class="sub">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def card(title: str, body: str) -> None:
    """A bordered explanation card."""
    st.markdown(f'<div class="hp-card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def split_bar() -> None:
    """The three-way split, drawn to scale. This is the honesty argument."""
    st.markdown(
        '<div class="hp-split">'
        '<div class="bar">'
        '<div class="seg train">TRAIN 60%</div>'
        '<div class="seg val">VALIDATION 20%</div>'
        '<div class="seg test">TEST 20%</div>'
        "</div>"
        '<div class="legend">'
        "<div><b>Tune on this</b>Every attempt is scored here.</div>"
        "<div><b>Decide here</b>Does the winner actually ship?</div>"
        "<div><b>Report this</b>Looked at once, at the very end.</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def steps(items: list[str]) -> None:
    """A short numbered list of what is about to happen."""
    body = "".join(
        f'<div class="hp-step"><div class="i">{i + 1}</div><div class="t">{text}</div></div>'
        for i, text in enumerate(items)
    )
    st.markdown(f'<div class="hp-steps">{body}</div>', unsafe_allow_html=True)
