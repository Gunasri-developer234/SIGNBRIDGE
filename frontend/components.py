import streamlit as st


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --sb-ink: #e8f0f3;
            --sb-muted: #9fb3bd;
            --sb-teal: #35d0bd;
            --sb-blue: #70a7ff;
            --sb-panel: rgba(15, 36, 49, .88);
            --sb-border: rgba(157, 190, 204, .15);
        }
        .stApp {
            background:
              radial-gradient(ellipse at 86% 0%, rgba(35, 122, 136, .18), transparent 34%),
              radial-gradient(ellipse at 0% 38%, rgba(41, 79, 133, .14), transparent 36%),
              #08141d;
            color: var(--sb-ink);
        }
        .block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 4rem; }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d202b 0%, #091720 100%);
            border-right: 1px solid var(--sb-border);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { color: #c6d5dc; }
        [data-testid="stSidebar"] [role="radiogroup"] { gap: .25rem; }
        [data-testid="stSidebar"] [data-testid="stRadio"] > label { font-weight: 600; }
        h1, h2, h3 { letter-spacing: -.025em; color: #f3f8fa; }
        h1 { font-size: clamp(2rem, 5vw, 3.2rem) !important; }
        p, li { color: #c0d0d7; }
        .sb-eyebrow {
            color: var(--sb-teal); text-transform: uppercase; letter-spacing: .16em;
            font-size: .73rem; font-weight: 800; margin: 0 0 .45rem;
        }
        .sb-subtitle { color: var(--sb-muted); font-size: 1.06rem; max-width: 850px; }
        .sb-card {
            background: linear-gradient(145deg, rgba(20, 45, 59, .96), rgba(11, 28, 39, .96));
            border: 1px solid var(--sb-border); border-radius: 18px;
            padding: 1.25rem 1.35rem; height: 100%;
            box-shadow: 0 12px 35px rgba(0,0,0,.12);
            transition: transform .18s ease, border-color .18s ease;
        }
        .sb-card:hover { transform: translateY(-2px); border-color: rgba(53,208,189,.4); }
        .sb-card h3 { margin: .25rem 0 .55rem; font-size: 1.08rem; }
        .sb-card p { color: var(--sb-muted); margin: 0; line-height: 1.55; }
        .sb-icon {
            width: 2.45rem; height: 2.45rem; border-radius: 12px; display: grid;
            place-items: center; background: rgba(53,208,189,.13); color: var(--sb-teal);
            font-size: 1.18rem; margin-bottom: .85rem;
        }
        .sb-hero {
            border: 1px solid rgba(53,208,189,.22); border-radius: 24px;
            padding: clamp(1.5rem, 4vw, 3rem);
            background: linear-gradient(120deg, rgba(14,42,55,.98), rgba(13,31,50,.92));
            box-shadow: 0 24px 70px rgba(0,0,0,.24);
        }
        .sb-rule { border: 0; border-top: 1px solid var(--sb-border); margin: 1.5rem 0; }
        .sb-note {
            padding: .85rem 1rem; border-radius: 12px; border-left: 3px solid var(--sb-blue);
            background: rgba(112,167,255,.08); color: #c7d8e6; line-height: 1.5;
        }
        div[data-testid="stMetric"] {
            background: rgba(17, 40, 53, .78); border: 1px solid var(--sb-border);
            border-radius: 15px; padding: 1rem 1.1rem;
        }
        div[data-testid="stMetricLabel"] { color: var(--sb-muted); }
        div[data-testid="stMetricValue"] { color: #eff8fa; }
        .stButton > button {
            border-radius: 10px; border: 1px solid rgba(53,208,189,.4);
            background: linear-gradient(90deg, #117c79, #146e8a); color: white;
            font-weight: 700; min-height: 2.6rem;
        }
        .stButton > button:hover { border-color: var(--sb-teal); color: white; }
        [data-testid="stFileUploader"] section {
            background: rgba(13, 31, 43, .72); border: 1px dashed rgba(159,179,189,.32);
            border-radius: 14px;
        }
        @media (max-width: 700px) {
            .block-container { padding: 1.2rem 1rem 3rem; }
            .sb-card { margin-bottom: .4rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_heading(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="sb-eyebrow">{eyebrow}</div><h1>{title}</h1>'
        + (f'<p class="sb-subtitle">{subtitle}</p>' if subtitle else ""),
        unsafe_allow_html=True,
    )


def feature_card(icon: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="sb-card">
          <div class="sb-icon">{icon}</div>
          <h3>{title}</h3>
          <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
