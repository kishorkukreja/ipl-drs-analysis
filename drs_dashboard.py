"""
IPL DRS Dashboard
=================
Interactive dashboard analyzing whether DRS is actually helpful in IPL.
Run: streamlit run drs_dashboard.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

# ── Page Config ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IPL DRS Analysis",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme Colors ───────────────────────────────────────────────────────
C = {
    "bg": "#0e1117",
    "card": "#161b22",
    "border": "#2d3139",
    "overturned": "#00d4aa",
    "upheld": "#ff4b6a",
    "umpires_call": "#ffc107",
    "batting": "#4fc3f7",
    "bowling": "#ff8a65",
    "accent": "#bb86fc",
    "text": "#e6eaf0",
    "dim": "#6b7280",
}

TEAM_SHORT = {
    "Chennai Super Kings": "CSK",
    "Delhi Capitals": "DC",
    "Delhi Daredevils": "DC",
    "Gujarat Titans": "GT",
    "Kings XI Punjab": "PBKS",
    "Kolkata Knight Riders": "KKR",
    "Lucknow Super Giants": "LSG",
    "Mumbai Indians": "MI",
    "Punjab Kings": "PBKS",
    "Rajasthan Royals": "RR",
    "Royal Challengers Bangalore": "RCB",
    "Royal Challengers Bengaluru": "RCB",
    "Sunrisers Hyderabad": "SRH",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=C["text"], family="DM Sans, sans-serif"),
    margin=dict(l=40, r=40, t=50, b=40),
    hoverlabel=dict(bgcolor=C["card"], font_size=13, font_color=C["text"]),
)


# ── Data Loading ───────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("IPL.csv", low_memory=False)
    drs = df[df["review_batter"].notna()].copy()
    drs["uc_flag"] = drs["umpires_call"].astype(str).str.lower() == "true"
    drs["review_won"] = drs["review_decision"] == "struck down"
    drs["match_won"] = drs["team_reviewed"] == drs["match_won_by"]
    drs["reviewer_role"] = "Unknown"
    drs.loc[drs["team_reviewed"] == drs["batting_team"], "reviewer_role"] = "Batting"
    drs.loc[drs["team_reviewed"] == drs["bowling_team"], "reviewer_role"] = "Bowling"
    drs["team_short"] = drs["team_reviewed"].map(TEAM_SHORT).fillna(drs["team_reviewed"])

    def _phase(over):
        if over < 6:
            return "Powerplay (0-5)"
        elif over < 10:
            return "Middle-1 (6-9)"
        elif over < 15:
            return "Middle-2 (10-14)"
        else:
            return "Death (15-19)"

    drs["phase"] = drs["over"].apply(_phase)
    return df, drs


df, drs = load_data()

# ── Custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Space+Grotesk:wght@500;700&display=swap');

    .stApp { background-color: #0e1117; }

    .metric-card {
        background: linear-gradient(135deg, #161b22 0%, #1a2030 100%);
        border: 1px solid #2d3139;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.4);
    }
    .metric-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.6rem;
        font-weight: 700;
        line-height: 1.1;
        margin-bottom: 4px;
    }
    .metric-label {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.85rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .metric-sub {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.8rem;
        color: #9ca3af;
        margin-top: 4px;
    }

    .verdict-box {
        background: linear-gradient(135deg, #0d2818 0%, #0a1f14 100%);
        border: 1px solid #00d4aa44;
        border-radius: 16px;
        padding: 32px;
        margin: 16px 0;
    }
    .verdict-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: #00d4aa;
        margin-bottom: 12px;
    }
    .verdict-text {
        font-family: 'DM Sans', sans-serif;
        font-size: 1rem;
        color: #c8d0da;
        line-height: 1.7;
    }

    .insight-chip {
        display: inline-block;
        background: #1a2030;
        border: 1px solid #2d3139;
        border-radius: 8px;
        padding: 8px 14px;
        margin: 4px;
        font-size: 0.85rem;
        color: #c8d0da;
    }

    div[data-testid="stSidebar"] {
        background: #0a0e14;
        border-right: 1px solid #2d3139;
    }

    .stSelectbox label, .stMultiSelect label {
        color: #a0a8b4 !important;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #2d3139;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: #6b7280;
        font-family: 'DM Sans', sans-serif;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: #161b22;
        color: #00d4aa !important;
        border-bottom: 2px solid #00d4aa;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar Filters ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏏 DRS Dashboard")
    st.markdown("**IPL 2018-2025**")
    st.markdown("---")

    years = sorted(drs["year"].unique())
    sel_years = st.slider("Season Range", min_value=int(min(years)), max_value=int(max(years)),
                          value=(int(min(years)), int(max(years))))

    all_teams = sorted(drs["team_short"].unique())
    sel_teams = st.multiselect("Teams", all_teams, default=all_teams)

    sel_role = st.selectbox("Reviewer Role", ["All", "Batting", "Bowling"])

    st.markdown("---")
    st.markdown("##### About")
    st.markdown(
        "Analyzing **872 DRS reviews** across 8 IPL seasons "
        "to answer: *Is DRS actually helpful, or just a time waste?*"
    )

# ── Apply Filters ──────────────────────────────────────────────────────
mask = (
    (drs["year"] >= sel_years[0])
    & (drs["year"] <= sel_years[1])
    & (drs["team_short"].isin(sel_teams))
)
if sel_role != "All":
    mask = mask & (drs["reviewer_role"] == sel_role)

filt = drs[mask].copy()


# ══════════════════════════════════════════════════════════════════════
# HERO HEADER + KPIs (always visible)
# ══════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center; padding: 20px 0 10px 0;">
    <h1 style="font-family:'Space Grotesk',sans-serif; font-size:2.5rem; font-weight:700;
               background: linear-gradient(90deg, #00d4aa, #4fc3f7, #bb86fc);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;
               margin-bottom:4px;">
        IPL DRS Analysis
    </h1>
    <p style="color:#6b7280; font-size:1.1rem; font-family:'DM Sans',sans-serif;">
        Is the Decision Review System actually helpful — or just a time waste?
    </p>
</div>
""", unsafe_allow_html=True)

total = len(filt)
struck = (filt["review_decision"] == "struck down").sum()
upheld = (filt["review_decision"] == "upheld").sum()
uc = filt["uc_flag"].sum()
clear_errors = struck - uc

if total == 0:
    st.warning("No data matches your filters. Adjust the sidebar selections.")
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value" style="color:#e6eaf0">{total}</div>
        <div class="metric-label">Total Reviews</div>
        <div class="metric-sub">{total / len(drs) * 100:.0f}% of all DRS data</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value" style="color:{C['overturned']}">{struck/total*100:.1f}%</div>
        <div class="metric-label">Overturned</div>
        <div class="metric-sub">{struck} decisions corrected</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value" style="color:{C['upheld']}">{upheld/total*100:.1f}%</div>
        <div class="metric-label">Upheld</div>
        <div class="metric-sub">{upheld} umpire was right</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value" style="color:{C['umpires_call']}">{uc/total*100:.1f}%</div>
        <div class="metric-label">Umpire's Call</div>
        <div class="metric-sub">{uc} borderline calls</div>
    </div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value" style="color:{C['accent']}">{clear_errors}</div>
        <div class="metric-label">Clear Errors Fixed</div>
        <div class="metric-sub">{clear_errors/total*100:.1f}% of all reviews</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🏟️ Teams & Roles",
    "🧠 DRS IQ",
    "🎳 Bowler Triggers",
    "🔍 Deep Dive",
])

avg_pct = struck / total * 100


# ── TAB 1: Overview ───────────────────────────────────────────────────
with tab1:
    col1, col2 = st.columns([1, 1.6])

    with col1:
        fig_donut = go.Figure(go.Pie(
            labels=["Clear Overturn", "Umpire's Call", "Upheld"],
            values=[clear_errors, uc, upheld],
            hole=0.55,
            marker=dict(colors=[C["overturned"], C["umpires_call"], C["upheld"]],
                        line=dict(color=C["bg"], width=3)),
            textinfo="label+percent",
            textfont=dict(size=13),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        ))
        fig_donut.add_annotation(
            text=f"<b>{total}</b><br><span style='font-size:12px;color:{C['dim']}'>Reviews</span>",
            showarrow=False, font=dict(size=24, color=C["text"]),
        )
        fig_donut.update_layout(**PLOTLY_LAYOUT, title="Decision Breakdown",
                                showlegend=True, height=420,
                                legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col2:
        yr = filt.groupby("year").agg(
            total=("review_decision", "size"),
            overturned=("review_decision", lambda x: (x == "struck down").sum()),
            upheld_n=("review_decision", lambda x: (x == "upheld").sum()),
            uc_n=("uc_flag", "sum"),
        ).sort_index()
        yr["clear"] = yr["overturned"] - yr["uc_n"]
        yr["success_pct"] = yr["overturned"] / yr["total"] * 100

        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(go.Bar(x=yr.index, y=yr["clear"], name="Clear Overturn",
                                   marker_color=C["overturned"], opacity=0.8), secondary_y=False)
        fig_trend.add_trace(go.Bar(x=yr.index, y=yr["uc_n"], name="Umpire's Call",
                                   marker_color=C["umpires_call"], opacity=0.8), secondary_y=False)
        fig_trend.add_trace(go.Bar(x=yr.index, y=yr["upheld_n"], name="Upheld",
                                   marker_color=C["upheld"], opacity=0.8), secondary_y=False)
        fig_trend.add_trace(go.Scatter(
            x=yr.index, y=yr["success_pct"], name="Success Rate",
            mode="lines+markers+text", text=[f"{v:.1f}%" for v in yr["success_pct"]],
            textposition="top center", textfont=dict(size=11, color=C["overturned"]),
            line=dict(color=C["overturned"], width=3), marker=dict(size=8),
        ), secondary_y=True)

        fig_trend.update_layout(**PLOTLY_LAYOUT, title="Season-wise Trend", barmode="stack", height=420,
                                legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
                                xaxis=dict(dtick=1))
        fig_trend.update_yaxes(title_text="Reviews", secondary_y=False, gridcolor="#1e2228")
        fig_trend.update_yaxes(title_text="Success %", secondary_y=True, range=[40, 95],
                               gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_trend, use_container_width=True)

    # Verdict
    st.markdown(f"""
    <div class="verdict-box">
        <div class="verdict-title">📋 Verdict: DRS is Definitively Helpful</div>
        <div class="verdict-text">
            Across <b>{total}</b> filtered reviews, <b>{struck/total*100:.1f}%</b> overturned the on-field decision.
            That's not a coin flip — teams are right <b>7 out of 10 times</b> when they challenge.<br><br>
            <b>{clear_errors}</b> clear umpiring errors ({clear_errors/total*100:.1f}%) were corrected — definitive
            wrong decisions that would have stood without DRS. The trend is upward: teams are getting <b>smarter</b>
            at using DRS each year.<br><br>
            <span style="color:{C['overturned']}; font-weight:700;">
            Bottom line: Without DRS, approximately {struck} wrong decisions across 8 IPL seasons would have
            gone uncorrected. DRS doesn't just add value — it's getting more valuable every year.</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── TAB 2: Teams & Roles ─────────────────────────────────────────────
with tab2:
    col3, col4 = st.columns([1.4, 1])

    with col3:
        ts = filt.groupby("team_short").agg(
            reviews=("review_decision", "size"),
            won=("review_decision", lambda x: (x == "struck down").sum()),
            lost=("review_decision", lambda x: (x == "upheld").sum()),
            uc_n=("uc_flag", "sum"),
        )
        ts["success_pct"] = ts["won"] / ts["reviews"] * 100
        ts["clear_pct"] = (ts["won"] - ts["uc_n"]) / ts["reviews"] * 100
        ts["uc_pct"] = ts["uc_n"] / ts["reviews"] * 100
        ts = ts.sort_values("success_pct", ascending=True)

        fig_team = go.Figure()
        fig_team.add_trace(go.Bar(
            y=ts.index, x=ts["clear_pct"], name="Clear Overturn %",
            orientation="h", marker_color=C["overturned"],
            hovertemplate="%{y}: %{x:.1f}% clear overturn<extra></extra>",
        ))
        fig_team.add_trace(go.Bar(
            y=ts.index, x=ts["uc_pct"], name="Umpire's Call %",
            orientation="h", marker_color=C["umpires_call"],
            hovertemplate="%{y}: %{x:.1f}% umpire's call<extra></extra>",
        ))
        fig_team.add_vline(x=avg_pct, line_dash="dash", line_color=C["dim"],
                           annotation_text=f"Avg: {avg_pct:.1f}%", annotation_font_color=C["dim"])
        for team, row in ts.iterrows():
            fig_team.add_annotation(
                x=row["success_pct"] + 2, y=team,
                text=f"<b>{row['success_pct']:.1f}%</b>  <span style='color:{C['dim']}'>(n={int(row['reviews'])})</span>",
                showarrow=False, font=dict(size=11), xanchor="left",
            )
        fig_team.update_layout(**PLOTLY_LAYOUT, title="Team-wise DRS Success Rate", barmode="stack",
                               height=450, xaxis=dict(title="Success Rate (%)", gridcolor="#1e2228"),
                               yaxis=dict(gridcolor="rgba(0,0,0,0)"),
                               legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
        st.plotly_chart(fig_team, use_container_width=True)

    with col4:
        roles = filt[filt["reviewer_role"] != "Unknown"].groupby("reviewer_role").agg(
            reviews=("review_decision", "size"),
            won=("review_decision", lambda x: (x == "struck down").sum()),
        )
        roles["success_pct"] = roles["won"] / roles["reviews"] * 100

        fig_role = go.Figure()
        for role, color in [("Batting", C["batting"]), ("Bowling", C["bowling"])]:
            if role in roles.index:
                fig_role.add_trace(go.Bar(
                    x=[role], y=[roles.loc[role, "success_pct"]], name=role,
                    marker_color=color, width=0.5,
                    text=[f"<b>{roles.loc[role, 'success_pct']:.1f}%</b><br><span style='font-size:11px'>n={int(roles.loc[role, 'reviews'])}</span>"],
                    textposition="outside", textfont=dict(size=14),
                    hovertemplate=f"{role}<br>Success: %{{y:.1f}}%<br>Reviews: {int(roles.loc[role, 'reviews'])}<extra></extra>",
                ))
        fig_role.add_hline(y=avg_pct, line_dash="dash", line_color=C["dim"],
                           annotation_text="Average", annotation_font_color=C["dim"])
        fig_role.update_layout(**PLOTLY_LAYOUT, title="Batting vs Bowling Reviews", height=450,
                               showlegend=False, yaxis=dict(title="Success Rate (%)", range=[0, 100], gridcolor="#1e2228"),
                               xaxis=dict(gridcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_role, use_container_width=True)

    # Phase + Innings row
    col5, col6 = st.columns([1.2, 1])

    with col5:
        phase_order = ["Powerplay (0-5)", "Middle-1 (6-9)", "Middle-2 (10-14)", "Death (15-19)"]
        ps = filt.groupby("phase").agg(
            reviews=("review_decision", "size"),
            won=("review_decision", lambda x: (x == "struck down").sum()),
        ).reindex(phase_order).dropna()
        ps["success_pct"] = ps["won"] / ps["reviews"] * 100

        fig_phase = make_subplots(specs=[[{"secondary_y": True}]])
        fig_phase.add_trace(go.Bar(
            x=ps.index, y=ps["reviews"], name="Total Reviews",
            marker_color=C["accent"], opacity=0.4,
        ), secondary_y=False)
        fig_phase.add_trace(go.Scatter(
            x=ps.index, y=ps["success_pct"], name="Success Rate",
            mode="lines+markers+text", text=[f"{v:.1f}%" for v in ps["success_pct"]],
            textposition="top center", textfont=dict(size=12, color=C["overturned"]),
            line=dict(color=C["overturned"], width=3), marker=dict(size=10),
            fill="tozeroy", fillcolor="rgba(0,212,170,0.08)",
        ), secondary_y=True)
        fig_phase.update_layout(**PLOTLY_LAYOUT, title="DRS Success by Match Phase", height=400,
                                legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center"))
        fig_phase.update_yaxes(title_text="Reviews", secondary_y=False, gridcolor="#1e2228")
        fig_phase.update_yaxes(title_text="Success %", secondary_y=True, range=[40, 90],
                               gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_phase, use_container_width=True)

    with col6:
        inn = filt[filt["innings"].isin([1, 2])].groupby("innings").agg(
            reviews=("review_decision", "size"),
            won=("review_decision", lambda x: (x == "struck down").sum()),
            lost=("review_decision", lambda x: (x == "upheld").sum()),
            uc_n=("uc_flag", "sum"),
        )
        inn["success_pct"] = inn["won"] / inn["reviews"] * 100

        fig_inn = go.Figure()
        for i_no, label in [(1, "1st Innings"), (2, "2nd Innings")]:
            if i_no in inn.index:
                r = inn.loc[i_no]
                fig_inn.add_trace(go.Bar(x=[label], y=[r["won"] - r["uc_n"]],
                                        name="Clear Overturn" if i_no == 1 else None,
                                        marker_color=C["overturned"], showlegend=(i_no == 1), width=0.45))
                fig_inn.add_trace(go.Bar(x=[label], y=[r["uc_n"]],
                                        name="Umpire's Call" if i_no == 1 else None,
                                        marker_color=C["umpires_call"], showlegend=(i_no == 1), width=0.45))
                fig_inn.add_trace(go.Bar(x=[label], y=[r["lost"]],
                                        name="Upheld" if i_no == 1 else None,
                                        marker_color=C["upheld"], showlegend=(i_no == 1), width=0.45))
                fig_inn.add_annotation(
                    x=label, y=r["reviews"] + 10,
                    text=f"<b>{r['success_pct']:.1f}%</b> success<br><span style='color:{C['dim']}'>n={int(r['reviews'])}</span>",
                    showarrow=False, font=dict(size=12),
                )
        fig_inn.update_layout(**PLOTLY_LAYOUT, title="1st vs 2nd Innings", barmode="stack", height=400,
                              legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center"),
                              yaxis=dict(title="Reviews", gridcolor="#1e2228"))
        st.plotly_chart(fig_inn, use_container_width=True)


# ── TAB 3: DRS IQ ────────────────────────────────────────────────────
with tab3:
    dim_color = C["dim"]
    st.markdown(f"""
    <div style="background:{C['card']}; border:1px solid {C['border']}; border-radius:12px;
                padding:16px 20px; margin-bottom:16px; font-size:0.9rem; color:{dim_color};">
        <b style="color:{C['text']};">How DRS IQ is calculated:</b>&ensp;
        <span style="color:{C['overturned']};">Success Rate</span> (40%) &ensp;|&ensp;
        <span style="color:{C['accent']};">Precision</span> (25%) — clear overturns / total overturns &ensp;|&ensp;
        <span style="color:{C['umpires_call']};">Discipline</span> (20%) — inverse of wasted reviews &ensp;|&ensp;
        <span style="color:{C['batting']};">Activity</span> (15%) — reviews per match normalized.
        &ensp;Score: <b>0–100</b>.
    </div>
    """, unsafe_allow_html=True)

    iq_rows = []
    for (team, year), grp in filt.groupby(["team_short", "year"]):
        n = len(grp)
        if n < 2:
            continue
        won = (grp["review_decision"] == "struck down").sum()
        upheld_n = (grp["review_decision"] == "upheld").sum()
        uc_n = grp["uc_flag"].sum()
        clear_ot = won - uc_n
        matches_played = df[
            (df["year"] == year)
            & ((df["batting_team"].map(TEAM_SHORT) == team) | (df["bowling_team"].map(TEAM_SHORT) == team))
        ]["match_id"].nunique()

        success_rate = won / n if n > 0 else 0
        precision = clear_ot / won if won > 0 else 0
        discipline = 1 - (upheld_n / n) if n > 0 else 0
        activity = min(n / max(matches_played, 1) / 3.0, 1.0)
        iq = success_rate * 40 + precision * 25 + discipline * 20 + activity * 15
        iq_rows.append({"team": team, "year": int(year), "iq": round(iq, 1),
                        "reviews": n, "success_pct": round(success_rate * 100, 1)})

    iq_df = pd.DataFrame(iq_rows)

    if len(iq_df) > 0:
        col_iq1, col_iq2 = st.columns([2, 1])

        with col_iq1:
            pivot = iq_df.pivot_table(index="team", columns="year", values="iq", aggfunc="first")
            pivot = pivot.reindex(sorted(pivot.index))
            hover_df = iq_df.pivot_table(index="team", columns="year", values="reviews", aggfunc="first").fillna(0)
            succ_df = iq_df.pivot_table(index="team", columns="year", values="success_pct", aggfunc="first").fillna(0)

            hover_text = []
            for team in pivot.index:
                row_text = []
                for yr_col in pivot.columns:
                    iq_val = pivot.loc[team, yr_col] if pd.notna(pivot.loc[team, yr_col]) else "N/A"
                    rev = int(hover_df.loc[team, yr_col]) if team in hover_df.index and yr_col in hover_df.columns else 0
                    sp = succ_df.loc[team, yr_col] if team in succ_df.index and yr_col in succ_df.columns else 0
                    row_text.append(f"<b>{team} {int(yr_col)}</b><br>DRS IQ: {iq_val}<br>Reviews: {rev}<br>Success: {sp}%")
                hover_text.append(row_text)

            fig_heatmap = go.Figure(go.Heatmap(
                z=pivot.values, x=[str(int(c)) for c in pivot.columns], y=pivot.index,
                hovertext=hover_text, hovertemplate="%{hovertext}<extra></extra>",
                colorscale=[[0, "#1a0a2e"], [0.3, "#3d1a78"], [0.5, "#6b3fa0"], [0.7, "#00b894"], [1, "#00d4aa"]],
                zmin=30, zmax=85,
                text=[[f"{v:.0f}" if pd.notna(v) else "" for v in row] for row in pivot.values],
                texttemplate="%{text}", textfont=dict(size=11, color="white"),
                colorbar=dict(title="IQ", tickfont=dict(color=C["dim"])),
            ))
            fig_heatmap.update_layout(**PLOTLY_LAYOUT, title="DRS IQ Score: Team x Season Heatmap", height=450,
                                      xaxis=dict(title="Season", gridcolor="rgba(0,0,0,0)"),
                                      yaxis=dict(gridcolor="rgba(0,0,0,0)", autorange="reversed"))
            st.plotly_chart(fig_heatmap, use_container_width=True)

        with col_iq2:
            overall_iq = iq_df.groupby("team").agg(
                avg_iq=("iq", "mean"), total_reviews=("reviews", "sum"),
                avg_success=("success_pct", "mean"), best_season_iq=("iq", "max"),
            ).sort_values("avg_iq", ascending=True)

            fig_rank = go.Figure()
            bar_colors = [C["overturned"] if iq >= overall_iq["avg_iq"].median() else C["accent"]
                          for iq in overall_iq["avg_iq"]]
            fig_rank.add_trace(go.Bar(
                y=overall_iq.index, x=overall_iq["avg_iq"], orientation="h",
                marker_color=bar_colors,
                text=[f"<b>{v:.1f}</b>" for v in overall_iq["avg_iq"]],
                textposition="outside", textfont=dict(size=11),
                hovertemplate=(
                    "<b>%{y}</b><br>Avg DRS IQ: %{x:.1f}<br>"
                    "Total Reviews: %{customdata[0]}<br>"
                    "Best Season IQ: %{customdata[1]:.1f}<extra></extra>"
                ),
                customdata=list(zip(overall_iq["total_reviews"].astype(int), overall_iq["best_season_iq"])),
            ))
            fig_rank.update_layout(**PLOTLY_LAYOUT, title="Overall DRS IQ Ranking", height=450,
                                   xaxis=dict(title="Average DRS IQ", gridcolor="#1e2228", range=[0, 100]),
                                   yaxis=dict(gridcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig_rank, use_container_width=True)

        st.markdown(f"<p style='color:{dim_color}; font-size:0.85rem; margin-top:-8px;'>"
                    "Hover over heatmap cells for detailed breakdown. "
                    "Purple = poor DRS usage, Teal = smart DRS usage.</p>",
                    unsafe_allow_html=True)


# ── TAB 4: Bowler Triggers ───────────────────────────────────────────
with tab4:
    bowl_reviews = filt[filt["reviewer_role"] == "Bowling"].copy()

    if len(bowl_reviews) > 0:
        min_reviews_bowler = st.slider("Minimum bowling reviews", 3, 15, 5, key="bowler_min")

        col_bw1, col_bw2 = st.columns([1.3, 1])

        with col_bw1:
            bw = bowl_reviews.groupby("bowler").agg(
                reviews=("review_decision", "size"),
                won=("review_decision", lambda x: (x == "struck down").sum()),
                lost=("review_decision", lambda x: (x == "upheld").sum()),
                uc_n=("uc_flag", "sum"),
            )
            bw["success_pct"] = bw["won"] / bw["reviews"] * 100
            bw = bw[bw["reviews"] >= min_reviews_bowler].sort_values("reviews", ascending=False).head(20)
            bw = bw.sort_values("reviews", ascending=True)

            fig_bowler = go.Figure()
            fig_bowler.add_trace(go.Bar(y=bw.index, x=bw["won"], name="Successful", orientation="h",
                                        marker_color=C["overturned"]))
            fig_bowler.add_trace(go.Bar(y=bw.index, x=bw["lost"], name="Unsuccessful", orientation="h",
                                        marker_color=C["upheld"]))
            for bowler, row in bw.iterrows():
                fig_bowler.add_annotation(x=row["reviews"] + 0.5, y=bowler,
                                          text=f"{row['success_pct']:.0f}%", showarrow=False,
                                          font=dict(size=10, color=C["overturned"]), xanchor="left")
            fig_bowler.update_layout(**PLOTLY_LAYOUT, title="Top Bowlers Triggering DRS Reviews",
                                     barmode="stack", height=520,
                                     xaxis=dict(title="Number of Reviews", gridcolor="#1e2228"),
                                     yaxis=dict(gridcolor="rgba(0,0,0,0)"),
                                     legend=dict(orientation="h", y=-0.06, x=0.5, xanchor="center"))
            st.plotly_chart(fig_bowler, use_container_width=True)

        with col_bw2:
            bw_all = bowl_reviews.groupby("bowler").agg(
                reviews=("review_decision", "size"),
                won=("review_decision", lambda x: (x == "struck down").sum()),
            )
            bw_all["success_pct"] = bw_all["won"] / bw_all["reviews"] * 100
            bw_qual = bw_all[bw_all["reviews"] >= min_reviews_bowler].copy()

            if len(bw_qual) > 0:
                fig_bw_scatter = go.Figure()
                fig_bw_scatter.add_trace(go.Scatter(
                    x=bw_qual["reviews"], y=bw_qual["success_pct"],
                    mode="markers+text",
                    marker=dict(
                        size=bw_qual["reviews"] * 1.2 + 6,
                        color=bw_qual["success_pct"],
                        colorscale=[[0, C["upheld"]], [0.5, C["umpires_call"]], [1, C["overturned"]]],
                        showscale=True,
                        colorbar=dict(title="Win%", tickfont=dict(color=C["dim"])),
                        line=dict(color=C["border"], width=1),
                    ),
                    text=[n.split()[-1] if r >= 10 or s >= 90 or s <= 55 else ""
                          for n, r, s in zip(bw_qual.index, bw_qual["reviews"], bw_qual["success_pct"])],
                    textposition="top center", textfont=dict(size=9, color=C["dim"]),
                    hovertemplate="<b>%{customdata[0]}</b><br>Reviews: %{x}<br>Success: %{y:.1f}%<extra></extra>",
                    customdata=[[n] for n in bw_qual.index],
                ))
                avg_s = bw_qual["success_pct"].mean()
                fig_bw_scatter.add_hline(y=avg_s, line_dash="dash", line_color=C["umpires_call"],
                                         annotation_text=f"Avg: {avg_s:.1f}%",
                                         annotation_font_color=C["umpires_call"])
                fig_bw_scatter.update_layout(**PLOTLY_LAYOUT, title="Bowler Volume vs Success", height=520,
                                             xaxis=dict(title="DRS Reviews Triggered", gridcolor="#1e2228"),
                                             yaxis=dict(title="Team Success Rate (%)", gridcolor="#1e2228"))
                st.plotly_chart(fig_bw_scatter, use_container_width=True)

        # Insights
        if len(bw) > 0:
            bw_sorted = bw.sort_values("reviews", ascending=False)
            top_vol = bw_sorted.index[0]
            top_vol_n = int(bw_sorted.iloc[0]["reviews"])
            top_vol_pct = bw_sorted.iloc[0]["success_pct"]
            bw_best = bw[bw["reviews"] >= min_reviews_bowler].sort_values("success_pct", ascending=False)
            best_bowler = bw_best.index[0] if len(bw_best) > 0 else "N/A"
            best_pct = bw_best.iloc[0]["success_pct"] if len(bw_best) > 0 else 0
            best_n = int(bw_best.iloc[0]["reviews"]) if len(bw_best) > 0 else 0

            st.markdown(f"""
            <div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:8px;">
                <div class="insight-chip"><b style="color:{C['bowling']}">Most Triggers:</b> {top_vol} ({top_vol_n} reviews, {top_vol_pct:.0f}% success)</div>
                <div class="insight-chip"><b style="color:{C['overturned']}">Most Accurate:</b> {best_bowler} ({best_pct:.0f}% on {best_n} reviews)</div>
                <div class="insight-chip"><b style="color:{C['accent']}">Pool:</b> {len(bowl_reviews)} bowling-side reviews</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No bowling-side reviews match your current filters.")


# ── TAB 5: Deep Dive ─────────────────────────────────────────────────
with tab5:
    col7, col8 = st.columns(2)

    # Umpire accuracy
    with col7:
        us = filt.groupby("umpire").agg(
            reviews=("review_decision", "size"),
            overturned=("review_decision", lambda x: (x == "struck down").sum()),
            uc_n=("uc_flag", "sum"),
        )
        us["err_pct"] = (us["overturned"] - us["uc_n"]) / us["reviews"] * 100
        qual = us[us["reviews"] >= 10].copy()

        if len(qual) > 0:
            fig_ump = go.Figure()
            fig_ump.add_trace(go.Scatter(
                x=qual["reviews"], y=qual["err_pct"], mode="markers+text",
                marker=dict(size=qual["reviews"] * 0.8 + 8, color=qual["err_pct"],
                            colorscale="RdYlGn_r", showscale=True,
                            colorbar=dict(title="Error %", tickfont=dict(color=C["dim"])),
                            line=dict(color=C["border"], width=1)),
                text=[n.split()[-1] if r >= 25 or e >= 60 or e <= 42 else ""
                      for n, r, e in zip(qual.index, qual["reviews"], qual["err_pct"])],
                textposition="top center", textfont=dict(size=10, color=C["dim"]),
                hovertemplate="<b>%{customdata[0]}</b><br>Reviews: %{x}<br>Error Rate: %{y:.1f}%<extra></extra>",
                customdata=[[n] for n in qual.index],
            ))
            avg_err = qual["err_pct"].mean()
            fig_ump.add_hline(y=avg_err, line_dash="dash", line_color=C["umpires_call"],
                              annotation_text=f"Avg: {avg_err:.1f}%", annotation_font_color=C["umpires_call"])
            fig_ump.update_layout(**PLOTLY_LAYOUT, title="Umpire Accuracy (min 10 reviews)", height=450,
                                  xaxis=dict(title="DRS Reviews Faced", gridcolor="#1e2228"),
                                  yaxis=dict(title="Clear Error Rate (%)", gridcolor="#1e2228"))
            st.plotly_chart(fig_ump, use_container_width=True)

    # Top batters
    with col8:
        bs = filt.groupby("review_batter").agg(
            reviews=("review_decision", "size"),
            saved=("review_decision", lambda x: (x == "struck down").sum()),
            out=("review_decision", lambda x: (x == "upheld").sum()),
        ).sort_values("reviews", ascending=False).head(15)
        bs["saved_pct"] = bs["saved"] / bs["reviews"] * 100
        bs = bs.sort_values("reviews")

        fig_bat = go.Figure()
        fig_bat.add_trace(go.Bar(y=bs.index, x=bs["saved"], name="Saved", orientation="h",
                                  marker_color=C["overturned"]))
        fig_bat.add_trace(go.Bar(y=bs.index, x=-bs["out"], name="Given Out", orientation="h",
                                  marker_color=C["upheld"], customdata=bs["out"]))
        for bat, row in bs.iterrows():
            fig_bat.add_annotation(x=row["saved"] + 0.5, y=bat, text=f"{row['saved_pct']:.0f}%",
                                   showarrow=False, font=dict(size=10, color=C["overturned"]), xanchor="left")
        fig_bat.update_layout(**PLOTLY_LAYOUT, title="Most Reviewed Batters", barmode="relative", height=450,
                              xaxis=dict(title="Reviews", gridcolor="#1e2228",
                                         tickvals=list(range(-15, 16, 5)),
                                         ticktext=[str(abs(v)) for v in range(-15, 16, 5)]),
                              yaxis=dict(gridcolor="rgba(0,0,0,0)"),
                              legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
        st.plotly_chart(fig_bat, use_container_width=True)

    # Wicket types + Match impact
    col9, col10 = st.columns(2)

    with col9:
        wk = filt[filt["wicket_kind"].notna()].groupby("wicket_kind").agg(
            reviews=("review_decision", "size"),
            won=("review_decision", lambda x: (x == "struck down").sum()),
        )
        wk["success_pct"] = wk["won"] / wk["reviews"] * 100
        wk = wk.sort_values("reviews", ascending=True)
        no_wk_count = filt["wicket_kind"].isna().sum()

        fig_wk = go.Figure()
        fig_wk.add_trace(go.Bar(
            y=wk.index, x=wk["reviews"], orientation="h",
            marker_color=[C["overturned"] if p > 60 else C["umpires_call"] for p in wk["success_pct"]],
            text=[f"{int(n)} reviews ({p:.0f}% success)" for n, p in zip(wk["reviews"], wk["success_pct"])],
            textposition="outside", textfont=dict(size=11),
            customdata=wk["success_pct"],
        ))
        fig_wk.add_annotation(x=0.95, y=0.95, xref="paper", yref="paper",
                              text=f"<b>{no_wk_count}</b> reviews had<br>no wicket on ball",
                              showarrow=False, font=dict(size=11, color=C["dim"]),
                              bgcolor=C["card"], bordercolor=C["border"], borderpad=8)
        fig_wk.update_layout(**PLOTLY_LAYOUT, title="DRS by Dismissal Type", height=350,
                             xaxis=dict(title="Number of Reviews", gridcolor="#1e2228"),
                             yaxis=dict(gridcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_wk, use_container_width=True)

    with col10:
        won_review = filt[filt["review_won"]]
        lost_review = filt[~filt["review_won"]]
        won_r_won_m = won_review["match_won"].sum()
        lost_r_won_m = lost_review["match_won"].sum()

        labels = ["Won DRS / Won Match", "Won DRS / Lost Match",
                  "Lost DRS / Won Match", "Lost DRS / Lost Match"]
        values = [won_r_won_m, len(won_review) - won_r_won_m,
                  lost_r_won_m, len(lost_review) - lost_r_won_m]
        colors_pie = [C["overturned"], "#006b55", C["upheld"], "#7a1f2e"]

        fig_impact = go.Figure(go.Pie(
            labels=labels, values=values,
            marker=dict(colors=colors_pie, line=dict(color=C["bg"], width=2)),
            textinfo="label+percent", textfont=dict(size=11), hole=0.3,
        ))
        fig_impact.update_layout(**PLOTLY_LAYOUT, title="DRS Review vs Match Outcome", height=350,
                                 legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center", font=dict(size=10)))
        st.plotly_chart(fig_impact, use_container_width=True)


# ── Footer ─────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="text-align:center; padding:20px 0 10px 0; border-top:1px solid {C['border']}; margin-top:20px;">
    <span style="color:{C['dim']}; font-size:0.85rem;">
        IPL DRS Analysis Dashboard · Data: IPL Ball-by-Ball 2018-2025 · Built with Streamlit + Plotly
    </span>
</div>
""", unsafe_allow_html=True)
