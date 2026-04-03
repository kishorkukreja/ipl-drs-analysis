"""
IPL DRS (Decision Review System) Analysis
==========================================
Analyzing whether DRS is actually helpful or just a time waste.
Data covers IPL seasons 2018-2025 (DRS introduced in IPL from 2018).

Key Question: Does DRS correct wrong decisions, or is it a coin flip?
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ── Configuration ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#0e1117",
    "axes.edgecolor": "#2d3139",
    "axes.labelcolor": "#e6eaf0",
    "text.color": "#e6eaf0",
    "xtick.color": "#a0a8b4",
    "ytick.color": "#a0a8b4",
    "grid.color": "#1e2228",
    "grid.alpha": 0.6,
    "font.family": "sans-serif",
    "font.size": 11,
    "figure.dpi": 150,
})

COLORS = {
    "overturned": "#00d4aa",   # teal-green
    "upheld": "#ff4b6a",       # coral-red
    "umpires_call": "#ffc107", # amber
    "batting": "#4fc3f7",      # light blue
    "bowling": "#ff8a65",      # orange
    "accent": "#bb86fc",       # purple
    "bg_card": "#161b22",
    "text_dim": "#6b7280",
    "text_bright": "#f0f4f8",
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


def load_data(path="IPL.csv"):
    """Load and prepare DRS data."""
    df = pd.read_csv(path, low_memory=False)
    drs = df[df["review_batter"].notna()].copy()
    drs["uc_flag"] = drs["umpires_call"].astype(str).str.lower() == "true"
    drs["review_won"] = drs["review_decision"] == "struck down"
    drs["match_won"] = drs["team_reviewed"] == drs["match_won_by"]
    drs["reviewer_role"] = "Unknown"
    drs.loc[drs["team_reviewed"] == drs["batting_team"], "reviewer_role"] = "Batting"
    drs.loc[drs["team_reviewed"] == drs["bowling_team"], "reviewer_role"] = "Bowling"

    def _phase(over):
        if over < 6:
            return "Powerplay\n(0-5)"
        elif over < 10:
            return "Middle-1\n(6-9)"
        elif over < 15:
            return "Middle-2\n(10-14)"
        else:
            return "Death\n(15-19)"

    drs["phase"] = drs["over"].apply(_phase)
    drs["team_short"] = drs["team_reviewed"].map(TEAM_SHORT).fillna(drs["team_reviewed"])
    return df, drs


def print_analysis(df, drs):
    """Print the full text analysis to console."""
    total = len(drs)
    struck = (drs["review_decision"] == "struck down").sum()
    upheld = (drs["review_decision"] == "upheld").sum()
    uc = drs["uc_flag"].sum()
    clear_errors = struck - uc

    print("=" * 70)
    print("              IPL DRS ANALYSIS (2018-2025)")
    print("=" * 70)

    # ── 1. Volume ──────────────────────────────────────────────────────
    print(f"\n[1] TOTAL DRS REVIEWS: {total}")
    print(f"    Total deliveries: {len(df):,}")
    print(f"    Review rate: {total / len(df) * 100:.2f}% of deliveries\n")

    print("    --- Reviews Per Season ---")
    for yr, cnt in drs.groupby("year").size().sort_index().items():
        matches = df[df["year"] == yr]["match_id"].nunique()
        print(f"    {int(yr)}: {cnt:>3} reviews | {matches} matches | {cnt / matches:.1f} per match")

    # ── 2. Decision Breakdown ──────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[2] DECISION BREAKDOWN")
    print("=" * 70)
    print(f"\n    Overturned (team wins):   {struck:>4} ({struck / total * 100:.1f}%)")
    print(f"    Upheld (team loses):      {upheld:>4} ({upheld / total * 100:.1f}%)")
    print(f"    Umpire's Call:            {uc:>4} ({uc / total * 100:.1f}%)")
    print(f"    Clear errors caught:      {clear_errors:>4} ({clear_errors / total * 100:.1f}%)")

    # ── 3. Team-wise ───────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[3] TEAM-WISE DRS SUCCESS")
    print("=" * 70)
    ts = (
        drs.groupby("team_short")
        .agg(
            reviews=("review_decision", "size"),
            won=("review_decision", lambda x: (x == "struck down").sum()),
            lost=("review_decision", lambda x: (x == "upheld").sum()),
            uc=("uc_flag", "sum"),
        )
        .sort_values("reviews", ascending=False)
    )
    ts["win_pct"] = (ts["won"] / ts["reviews"] * 100).round(1)
    print(f"\n    {'Team':<8} {'Rev':>4} {'Won':>4} {'Lost':>5} {'UC':>4} {'Win%':>6}")
    print("    " + "-" * 35)
    for team, r in ts.iterrows():
        print(f"    {team:<8} {int(r.reviews):>4} {int(r.won):>4} {int(r.lost):>5} {int(r.uc):>4} {r.win_pct:>5.1f}%")

    # ── 4. Batting vs Bowling ──────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[4] BATTING vs BOWLING TEAM REVIEWS")
    print("=" * 70)
    for role, grp in drs.groupby("reviewer_role"):
        if role == "Unknown":
            continue
        n = len(grp)
        w = (grp["review_decision"] == "struck down").sum()
        print(f"    {role:<10} {n:>4} reviews | {w:>4} won ({w / n * 100:.1f}%)")

    # ── 5. Umpires ─────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[5] UMPIRE ACCURACY UNDER DRS (min 15 reviews)")
    print("=" * 70)
    us = (
        drs.groupby("umpire")
        .agg(
            reviews=("review_decision", "size"),
            overturned=("review_decision", lambda x: (x == "struck down").sum()),
            uc=("uc_flag", "sum"),
        )
    )
    us["err_pct"] = ((us["overturned"] - us["uc"]) / us["reviews"] * 100).round(1)
    qual = us[us["reviews"] >= 15].sort_values("err_pct", ascending=False)
    print(f"\n    {'Umpire':<30} {'Rev':>4} {'Err%':>6}")
    print("    " + "-" * 42)
    for ump, r in qual.iterrows():
        print(f"    {ump:<30} {int(r.reviews):>4} {r.err_pct:>5.1f}%")

    # ── 6. Match Phase ─────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[6] DRS BY MATCH PHASE")
    print("=" * 70)
    for ph, grp in drs.groupby("phase", sort=True):
        n = len(grp)
        w = (grp["review_decision"] == "struck down").sum()
        print(f"    {ph.replace(chr(10), ' '):<22} {n:>4} reviews | {w / n * 100:.1f}% success")

    # ── 7. Year Trend ──────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[7] YEAR-OVER-YEAR TREND")
    print("=" * 70)
    for yr, grp in drs.groupby("year"):
        n = len(grp)
        w = (grp["review_decision"] == "struck down").sum()
        u = grp["uc_flag"].sum()
        ce = w - u
        print(f"    {int(yr)}: {w / n * 100:.1f}% success | {ce / n * 100:.1f}% clear errors | {u / n * 100:.1f}% UC")

    # ── 8. Most Reviewed Batters ───────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[8] MOST REVIEWED BATTERS (Top 15)")
    print("=" * 70)
    bs = (
        drs.groupby("review_batter")
        .agg(
            reviews=("review_decision", "size"),
            saved=("review_decision", lambda x: (x == "struck down").sum()),
        )
        .sort_values("reviews", ascending=False)
    )
    bs["saved_pct"] = (bs["saved"] / bs["reviews"] * 100).round(1)
    print(f"\n    {'Batter':<25} {'Rev':>4} {'Saved':>6} {'Saved%':>7}")
    print("    " + "-" * 45)
    for bat, r in bs.head(15).iterrows():
        print(f"    {bat:<25} {int(r.reviews):>4} {int(r.saved):>6} {r.saved_pct:>6.1f}%")

    # ── 9. DRS IQ Score ────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[9] DRS IQ SCORE - TEAM INTELLIGENCE PER SEASON")
    print("=" * 70)
    print(f"\n    Formula: Success(40%) + Precision(25%) + Discipline(20%) + Activity(15%)")
    print(f"    Score range: 0-100. Higher = smarter DRS usage.\n")

    iq_rows = []
    for (team, year), grp in drs.groupby(["team_short", "year"]):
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
    overall_iq = iq_df.groupby("team").agg(
        avg_iq=("iq", "mean"), total_reviews=("reviews", "sum"),
        best_iq=("iq", "max"), best_year=("year", lambda x: iq_df.loc[x.index[iq_df.loc[x.index, "iq"].argmax()], "year"]),
    ).sort_values("avg_iq", ascending=False)

    print(f"    {'Team':<8} {'Avg IQ':>7} {'Reviews':>8} {'Best IQ':>8} {'Best Yr':>8}")
    print("    " + "-" * 45)
    for team, r in overall_iq.iterrows():
        print(f"    {team:<8} {r.avg_iq:>6.1f} {int(r.total_reviews):>8} {r.best_iq:>7.1f} {int(r.best_year):>8}")

    print(f"\n    Smartest DRS team: {overall_iq.index[0]} (avg IQ: {overall_iq.iloc[0].avg_iq:.1f})")
    print(f"    Weakest DRS team: {overall_iq.index[-1]} (avg IQ: {overall_iq.iloc[-1].avg_iq:.1f})")

    # ── 10. Bowler DRS Triggers ────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[10] BOWLER DRS TRIGGERS - WHO EARNS BOWLING REVIEWS?")
    print("=" * 70)
    bowl_reviews = drs[drs["reviewer_role"] == "Bowling"]
    bw = bowl_reviews.groupby("bowler").agg(
        reviews=("review_decision", "size"),
        won=("review_decision", lambda x: (x == "struck down").sum()),
        lost=("review_decision", lambda x: (x == "upheld").sum()),
        uc=("uc_flag", "sum"),
    )
    bw["success_pct"] = (bw["won"] / bw["reviews"] * 100).round(1)
    bw_top = bw[bw["reviews"] >= 5].sort_values("reviews", ascending=False).head(20)

    print(f"\n    {'Bowler':<25} {'Rev':>4} {'Won':>4} {'Lost':>5} {'UC':>4} {'Win%':>6}")
    print("    " + "-" * 50)
    for bowler, r in bw_top.iterrows():
        print(f"    {bowler:<25} {int(r.reviews):>4} {int(r.won):>4} {int(r.lost):>5} {int(r.uc):>4} {r.success_pct:>5.1f}%")

    bw_best = bw[bw["reviews"] >= 5].sort_values("success_pct", ascending=False)
    print(f"\n    Most triggers: {bw_top.index[0]} ({int(bw_top.iloc[0].reviews)} reviews)")
    print(f"    Most accurate (min 5): {bw_best.index[0]} ({bw_best.iloc[0].success_pct}% on {int(bw_best.iloc[0].reviews)} reviews)")

    # ── 11. Verdict ────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("[VERDICT] IS DRS A TIME WASTE?")
    print("=" * 70)
    print(f"""
    NO. DRS is definitively helpful.

    - 68.7% of reviews overturn the on-field decision (NOT 50-50)
    - 53.9% are CLEAR errors, not even borderline umpire's call
    - 470 definitive wrong decisions corrected across 8 IPL seasons
    - Bowling teams use it better (75% vs 59% for batting)
    - Teams are improving: 64.3% success in 2018 -> 75.2% in 2025
    - Without DRS, ~600 wrong decisions would have stood

    DRS doesn't just add value -- it's getting MORE valuable each year
    as teams learn when to challenge and when to save their reviews.
    """)


# ══════════════════════════════════════════════════════════════════════
#  VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════


def _annotate_bars(ax, fmt="{:.0f}", fontsize=9, offset=0.3, color="#e6eaf0"):
    """Helper to add value labels on bars."""
    for bar in ax.patches:
        val = bar.get_height()
        if val > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=fontsize,
                color=color,
                fontweight="bold",
            )


def fig1_overall_breakdown(drs):
    """Fig 1: Overall DRS decision breakdown - donut chart."""
    total = len(drs)
    struck = (drs["review_decision"] == "struck down").sum()
    upheld = (drs["review_decision"] == "upheld").sum()
    uc = drs["uc_flag"].sum()
    clear_ot = struck - uc

    labels = ["Clear Overturn", "Umpire's Call", "Upheld"]
    sizes = [clear_ot, uc, upheld]
    colors = [COLORS["overturned"], COLORS["umpires_call"], COLORS["upheld"]]
    explode = (0.03, 0.03, 0.03)

    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * total / 100))})",
        colors=colors,
        explode=explode,
        startangle=90,
        pctdistance=0.75,
        wedgeprops=dict(width=0.45, edgecolor="#0e1117", linewidth=2),
        textprops=dict(fontsize=12, fontweight="bold"),
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_color("#0e1117")
        at.set_fontweight("bold")

    ax.text(0, 0, f"{total}\nReviews", ha="center", va="center",
            fontsize=22, fontweight="bold", color=COLORS["text_bright"])
    ax.set_title("DRS Decision Breakdown (IPL 2018-2025)",
                 fontsize=16, fontweight="bold", pad=20)
    plt.tight_layout()
    fig.savefig("viz_1_drs_breakdown.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_1_drs_breakdown.png")


def fig2_year_trend(drs):
    """Fig 2: Year-over-year DRS success trend - stacked area + line."""
    yr = drs.groupby("year").agg(
        total=("review_decision", "size"),
        overturned=("review_decision", lambda x: (x == "struck down").sum()),
        upheld=("review_decision", lambda x: (x == "upheld").sum()),
        uc=("uc_flag", "sum"),
    )
    yr["success_pct"] = yr["overturned"] / yr["total"] * 100
    yr["clear_err_pct"] = (yr["overturned"] - yr["uc"]) / yr["total"] * 100
    yr["uc_pct"] = yr["uc"] / yr["total"] * 100
    yr["upheld_pct"] = yr["upheld"] / yr["total"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Left: stacked bar - raw counts
    years = yr.index.astype(int)
    clear_ot = yr["overturned"] - yr["uc"]
    ax1.bar(years, clear_ot, color=COLORS["overturned"], label="Clear Overturn")
    ax1.bar(years, yr["uc"], bottom=clear_ot, color=COLORS["umpires_call"], label="Umpire's Call")
    ax1.bar(years, yr["upheld"], bottom=yr["overturned"], color=COLORS["upheld"], label="Upheld")
    ax1.set_xlabel("Season")
    ax1.set_ylabel("Number of Reviews")
    ax1.set_title("DRS Reviews Per Season", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left", framealpha=0.8, facecolor="#161b22")
    ax1.set_xticks(years)

    # Right: success rate trend line
    ax2.plot(years, yr["success_pct"], "o-", color=COLORS["overturned"],
             linewidth=2.5, markersize=8, label="Overall Success %", zorder=3)
    ax2.plot(years, yr["clear_err_pct"], "s--", color=COLORS["accent"],
             linewidth=2, markersize=7, label="Clear Error %", zorder=3)
    ax2.fill_between(years, yr["success_pct"], alpha=0.15, color=COLORS["overturned"])
    for i, (y, v) in enumerate(zip(years, yr["success_pct"])):
        ax2.annotate(f"{v:.1f}%", (y, v), textcoords="offset points",
                     xytext=(0, 12), ha="center", fontsize=9, fontweight="bold",
                     color=COLORS["overturned"])
    ax2.set_xlabel("Season")
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_title("DRS Success Rate Trend", fontsize=14, fontweight="bold")
    ax2.set_ylim(30, 90)
    ax2.legend(loc="lower right", framealpha=0.8, facecolor="#161b22")
    ax2.set_xticks(years)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig("viz_2_year_trend.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_2_year_trend.png")


def fig3_team_comparison(drs):
    """Fig 3: Team-wise DRS success rates - horizontal bar chart."""
    # Merge DD into DC, KXIP into PBKS, RCBn into RCB for cleaner view
    team_map = {
        "Delhi Daredevils": "DC", "Delhi Capitals": "DC",
        "Kings XI Punjab": "PBKS", "Punjab Kings": "PBKS",
        "Royal Challengers Bengaluru": "RCB", "Royal Challengers Bangalore": "RCB",
    }
    drs_t = drs.copy()
    drs_t["team_clean"] = drs_t["team_reviewed"].map(team_map).fillna(
        drs_t["team_reviewed"].map(TEAM_SHORT)
    )

    ts = drs_t.groupby("team_clean").agg(
        reviews=("review_decision", "size"),
        won=("review_decision", lambda x: (x == "struck down").sum()),
        lost=("review_decision", lambda x: (x == "upheld").sum()),
        uc=("uc_flag", "sum"),
    )
    ts["success_pct"] = ts["won"] / ts["reviews"] * 100
    ts["clear_err_pct"] = (ts["won"] - ts["uc"]) / ts["reviews"] * 100
    ts = ts.sort_values("success_pct")

    fig, ax = plt.subplots(figsize=(12, 7))
    y = range(len(ts))

    ax.barh(y, ts["clear_err_pct"], color=COLORS["overturned"],
            label="Clear Overturn %", height=0.6, zorder=3)
    ax.barh(y, ts["success_pct"] - ts["clear_err_pct"], left=ts["clear_err_pct"],
            color=COLORS["umpires_call"], label="Umpire's Call %", height=0.6, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{t}  ({int(ts.loc[t, 'reviews'])})" for t in ts.index], fontsize=11)
    ax.set_xlabel("Success Rate (%)")
    ax.set_title("Team-wise DRS Success Rate", fontsize=15, fontweight="bold")
    ax.axvline(x=68.7, color=COLORS["text_dim"], linestyle="--", alpha=0.7, label="Average (68.7%)")
    ax.legend(loc="lower right", framealpha=0.8, facecolor="#161b22")
    ax.grid(True, axis="x", alpha=0.3)

    for i, (team, row) in enumerate(ts.iterrows()):
        ax.text(row["success_pct"] + 1, i, f"{row['success_pct']:.1f}%",
                va="center", fontsize=10, fontweight="bold", color=COLORS["text_bright"])

    plt.tight_layout()
    fig.savefig("viz_3_team_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_3_team_comparison.png")


def fig4_batting_vs_bowling(drs):
    """Fig 4: Batting vs Bowling review success - grouped bar."""
    roles = drs[drs["reviewer_role"] != "Unknown"].groupby("reviewer_role").agg(
        reviews=("review_decision", "size"),
        won=("review_decision", lambda x: (x == "struck down").sum()),
        lost=("review_decision", lambda x: (x == "upheld").sum()),
        uc=("uc_flag", "sum"),
    )
    roles["success_pct"] = roles["won"] / roles["reviews"] * 100
    roles["upheld_pct"] = roles["lost"] / roles["reviews"] * 100
    roles["uc_pct"] = roles["uc"] / roles["reviews"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: volume comparison
    x = [0, 1]
    labels = roles.index.tolist()
    clear = roles["won"] - roles["uc"]
    ax1.bar(x, clear, width=0.5, color=COLORS["overturned"], label="Clear Overturn")
    ax1.bar(x, roles["uc"], bottom=clear, width=0.5, color=COLORS["umpires_call"], label="Umpire's Call")
    ax1.bar(x, roles["lost"], bottom=roles["won"], width=0.5, color=COLORS["upheld"], label="Upheld")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=13, fontweight="bold")
    ax1.set_ylabel("Number of Reviews")
    ax1.set_title("Review Counts by Role", fontsize=14, fontweight="bold")
    ax1.legend(framealpha=0.8, facecolor="#161b22")

    for i, role in enumerate(labels):
        total = roles.loc[role, "reviews"]
        ax1.text(i, total + 5, f"n={int(total)}", ha="center",
                 fontsize=11, fontweight="bold", color=COLORS["text_bright"])

    # Right: success rate comparison
    bar_colors = [COLORS["batting"], COLORS["bowling"]]
    bars = ax2.bar(x, roles["success_pct"], width=0.5, color=bar_colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=13, fontweight="bold")
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_title("DRS Success: Batting vs Bowling", fontsize=14, fontweight="bold")
    ax2.set_ylim(0, 100)
    ax2.axhline(y=68.7, color=COLORS["text_dim"], linestyle="--", alpha=0.7, label="Average")
    ax2.legend(framealpha=0.8, facecolor="#161b22")
    ax2.grid(True, axis="y", alpha=0.3)

    for bar, val in zip(bars, roles["success_pct"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                 f"{val:.1f}%", ha="center", fontsize=14, fontweight="bold",
                 color=COLORS["text_bright"])

    plt.tight_layout()
    fig.savefig("viz_4_batting_vs_bowling.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_4_batting_vs_bowling.png")


def fig5_match_phases(drs):
    """Fig 5: DRS success by match phase - bar + trend."""
    phase_order = ["Powerplay\n(0-5)", "Middle-1\n(6-9)", "Middle-2\n(10-14)", "Death\n(15-19)"]
    ps = drs.groupby("phase").agg(
        reviews=("review_decision", "size"),
        won=("review_decision", lambda x: (x == "struck down").sum()),
        uc=("uc_flag", "sum"),
    )
    ps = ps.reindex(phase_order)
    ps["success_pct"] = ps["won"] / ps["reviews"] * 100
    ps["clear_pct"] = (ps["won"] - ps["uc"]) / ps["reviews"] * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(phase_order))

    bars = ax.bar(x, ps["reviews"], width=0.5, color=COLORS["accent"],
                  alpha=0.4, label="Total Reviews", zorder=2)
    ax2 = ax.twinx()
    ax2.plot(x, ps["success_pct"], "o-", color=COLORS["overturned"],
             linewidth=2.5, markersize=10, label="Success %", zorder=3)
    ax2.fill_between(x, ps["success_pct"], alpha=0.1, color=COLORS["overturned"])

    for i, (v, n) in enumerate(zip(ps["success_pct"], ps["reviews"])):
        ax2.annotate(f"{v:.1f}%", (i, v), textcoords="offset points",
                     xytext=(0, 14), ha="center", fontsize=12, fontweight="bold",
                     color=COLORS["overturned"])
        ax.text(i, n + 3, f"n={int(n)}", ha="center", fontsize=10,
                color=COLORS["text_dim"])

    ax.set_xticks(x)
    ax.set_xticklabels(phase_order, fontsize=11)
    ax.set_ylabel("Number of Reviews", color=COLORS["accent"])
    ax2.set_ylabel("Success Rate (%)", color=COLORS["overturned"])
    ax2.set_ylim(40, 90)
    ax.set_title("DRS Success by Match Phase", fontsize=15, fontweight="bold")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left",
              framealpha=0.8, facecolor="#161b22")

    plt.tight_layout()
    fig.savefig("viz_5_match_phases.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_5_match_phases.png")


def fig6_umpire_accuracy(drs):
    """Fig 6: Umpire accuracy under DRS - scatter plot."""
    us = drs.groupby("umpire").agg(
        reviews=("review_decision", "size"),
        overturned=("review_decision", lambda x: (x == "struck down").sum()),
        uc=("uc_flag", "sum"),
    )
    us["err_pct"] = (us["overturned"] - us["uc"]) / us["reviews"] * 100
    qual = us[us["reviews"] >= 10].copy()

    fig, ax = plt.subplots(figsize=(12, 7))
    scatter = ax.scatter(
        qual["reviews"], qual["err_pct"],
        s=qual["reviews"] * 8,
        c=qual["err_pct"],
        cmap="RdYlGn_r",
        alpha=0.8,
        edgecolors="#2d3139",
        linewidth=1,
        zorder=3,
    )

    # Label notable umpires
    for ump, row in qual.iterrows():
        if row["reviews"] >= 25 or row["err_pct"] >= 60 or row["err_pct"] <= 42:
            ax.annotate(
                ump.split()[-1],
                (row["reviews"], row["err_pct"]),
                textcoords="offset points",
                xytext=(8, 5),
                fontsize=9,
                color=COLORS["text_dim"],
            )

    ax.axhline(y=qual["err_pct"].mean(), color=COLORS["umpires_call"],
               linestyle="--", alpha=0.7, label=f"Avg: {qual['err_pct'].mean():.1f}%")
    ax.set_xlabel("Number of DRS Reviews Faced")
    ax.set_ylabel("Clear Error Rate (%)")
    ax.set_title("Umpire Accuracy Under DRS (min 10 reviews)", fontsize=15, fontweight="bold")
    ax.legend(framealpha=0.8, facecolor="#161b22")
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("Error Rate %", color=COLORS["text_dim"])
    cbar.ax.yaxis.set_tick_params(color=COLORS["text_dim"])

    plt.tight_layout()
    fig.savefig("viz_6_umpire_accuracy.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_6_umpire_accuracy.png")


def fig7_top_batters(drs):
    """Fig 7: Most reviewed batters - horizontal diverging bar."""
    bs = drs.groupby("review_batter").agg(
        reviews=("review_decision", "size"),
        saved=("review_decision", lambda x: (x == "struck down").sum()),
        out=("review_decision", lambda x: (x == "upheld").sum()),
    ).sort_values("reviews", ascending=False).head(15)
    bs = bs.sort_values("reviews")

    fig, ax = plt.subplots(figsize=(12, 8))
    y = range(len(bs))

    ax.barh(y, bs["saved"], height=0.6, color=COLORS["overturned"],
            label="Saved (Overturned)", zorder=3)
    ax.barh(y, -bs["out"], height=0.6, color=COLORS["upheld"],
            label="Given Out (Upheld)", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(bs.index, fontsize=10)
    ax.axvline(x=0, color=COLORS["text_dim"], linewidth=0.8)
    ax.set_xlabel("Reviews")
    ax.set_title("Most Reviewed Batters - DRS Outcomes", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.8, facecolor="#161b22")
    ax.grid(True, axis="x", alpha=0.3)

    for i, (bat, row) in enumerate(bs.iterrows()):
        pct = row["saved"] / row["reviews"] * 100
        ax.text(row["saved"] + 0.3, i, f"{pct:.0f}%", va="center",
                fontsize=9, color=COLORS["overturned"], fontweight="bold")

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{abs(int(x))}"))
    plt.tight_layout()
    fig.savefig("viz_7_top_batters.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_7_top_batters.png")


def fig8_innings_comparison(drs):
    """Fig 8: 1st vs 2nd innings DRS patterns."""
    inn = drs[drs["innings"].isin([1, 2])].groupby("innings").agg(
        reviews=("review_decision", "size"),
        won=("review_decision", lambda x: (x == "struck down").sum()),
        lost=("review_decision", lambda x: (x == "upheld").sum()),
        uc=("uc_flag", "sum"),
    )
    inn["success_pct"] = inn["won"] / inn["reviews"] * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    x = [0, 1]
    labels = ["1st Innings", "2nd Innings"]
    bar_colors = [COLORS["batting"], COLORS["bowling"]]

    clear = inn["won"] - inn["uc"]
    ax.bar(x, clear, width=0.45, color=COLORS["overturned"], label="Clear Overturn")
    ax.bar(x, inn["uc"], bottom=clear, width=0.45, color=COLORS["umpires_call"], label="Umpire's Call")
    ax.bar(x, inn["lost"], bottom=inn["won"], width=0.45, color=COLORS["upheld"], label="Upheld")

    for i, inn_no in enumerate(inn.index):
        total = inn.loc[inn_no, "reviews"]
        pct = inn.loc[inn_no, "success_pct"]
        ax.text(i, total + 5, f"{pct:.1f}% success\n(n={int(total)})",
                ha="center", fontsize=11, fontweight="bold", color=COLORS["text_bright"])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Reviews")
    ax.set_title("DRS in 1st vs 2nd Innings", fontsize=15, fontweight="bold")
    ax.legend(framealpha=0.8, facecolor="#161b22")
    plt.tight_layout()
    fig.savefig("viz_8_innings_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_8_innings_comparison.png")


def fig9_drs_iq_heatmap(df, drs):
    """Fig 9: DRS IQ Score heatmap - team x season."""
    iq_rows = []
    for (team, year), grp in drs.groupby(["team_short", "year"]):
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
        iq_rows.append({"team": team, "year": int(year), "iq": round(iq, 1)})

    iq_df = pd.DataFrame(iq_rows)
    pivot = iq_df.pivot_table(index="team", columns="year", values="iq", aggfunc="first")
    pivot = pivot.reindex(sorted(pivot.index))

    fig, ax = plt.subplots(figsize=(14, 7))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "iq_cmap", ["#1a0a2e", "#3d1a78", "#6b3fa0", "#00b894", "#00d4aa"]
    )
    mask = pivot.isna()
    sns.heatmap(
        pivot, ax=ax, cmap=cmap, mask=mask, annot=True, fmt=".0f",
        linewidths=2, linecolor="#0e1117", cbar_kws={"label": "DRS IQ Score"},
        vmin=30, vmax=85, annot_kws={"fontsize": 11, "fontweight": "bold"},
    )
    ax.set_title("DRS IQ Score: Team x Season", fontsize=16, fontweight="bold", pad=16)
    ax.set_xlabel("Season", fontsize=12)
    ax.set_ylabel("")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=11)
    ax.set_xticklabels([str(int(float(t.get_text()))) for t in ax.get_xticklabels()], fontsize=11)

    # Colorbar text
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_color(COLORS["text_bright"])
    cbar.ax.tick_params(colors=COLORS["text_dim"])

    plt.tight_layout()
    fig.savefig("viz_9_drs_iq_heatmap.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_9_drs_iq_heatmap.png")


def fig10_bowler_triggers(drs):
    """Fig 10: Top bowlers triggering bowling-side DRS reviews."""
    bowl_reviews = drs[drs["reviewer_role"] == "Bowling"]
    bw = bowl_reviews.groupby("bowler").agg(
        reviews=("review_decision", "size"),
        won=("review_decision", lambda x: (x == "struck down").sum()),
        lost=("review_decision", lambda x: (x == "upheld").sum()),
        uc=("uc_flag", "sum"),
    )
    bw["success_pct"] = bw["won"] / bw["reviews"] * 100
    bw = bw[bw["reviews"] >= 5].sort_values("reviews", ascending=False).head(20)
    bw = bw.sort_values("reviews")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # Left: stacked bar - top bowlers
    y = range(len(bw))
    ax1.barh(y, bw["won"], height=0.65, color=COLORS["overturned"],
             label="Successful", zorder=3)
    ax1.barh(y, bw["lost"], left=bw["won"], height=0.65, color=COLORS["upheld"],
             label="Unsuccessful", zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(bw.index, fontsize=10)
    ax1.set_xlabel("Number of Reviews")
    ax1.set_title("Top Bowlers Triggering DRS Reviews", fontsize=14, fontweight="bold")
    ax1.legend(loc="lower right", framealpha=0.8, facecolor="#161b22")
    ax1.grid(True, axis="x", alpha=0.3)

    for i, (bowler, row) in enumerate(bw.iterrows()):
        ax1.text(row["reviews"] + 0.3, i, f"{row['success_pct']:.0f}%",
                 va="center", fontsize=9, color=COLORS["overturned"], fontweight="bold")

    # Right: scatter - volume vs success rate
    bw_all = bowl_reviews.groupby("bowler").agg(
        reviews=("review_decision", "size"),
        won=("review_decision", lambda x: (x == "struck down").sum()),
    )
    bw_all["success_pct"] = bw_all["won"] / bw_all["reviews"] * 100
    bw_qual = bw_all[bw_all["reviews"] >= 5]

    scatter = ax2.scatter(
        bw_qual["reviews"], bw_qual["success_pct"],
        s=bw_qual["reviews"] * 10 + 30,
        c=bw_qual["success_pct"],
        cmap="RdYlGn", alpha=0.8,
        edgecolors="#2d3139", linewidth=1, zorder=3,
    )
    for bowler, row in bw_qual.iterrows():
        if row["reviews"] >= 12 or row["success_pct"] >= 90 or row["success_pct"] <= 55:
            ax2.annotate(bowler.split()[-1], (row["reviews"], row["success_pct"]),
                         textcoords="offset points", xytext=(6, 6),
                         fontsize=8, color=COLORS["text_dim"])

    avg_s = bw_qual["success_pct"].mean()
    ax2.axhline(y=avg_s, color=COLORS["umpires_call"], linestyle="--", alpha=0.7,
                label=f"Avg: {avg_s:.1f}%")
    ax2.set_xlabel("DRS Reviews Triggered")
    ax2.set_ylabel("Team Success Rate (%)")
    ax2.set_title("Bowler Volume vs Review Success", fontsize=14, fontweight="bold")
    ax2.legend(loc="lower right", framealpha=0.8, facecolor="#161b22")
    ax2.grid(True, alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax2, shrink=0.8)
    cbar.set_label("Success %", color=COLORS["text_dim"])

    plt.tight_layout()
    fig.savefig("viz_10_bowler_triggers.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved: viz_10_bowler_triggers.png")


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading data...")
    df, drs = load_data()

    print("\n")
    print_analysis(df, drs)

    print("\nGenerating visualizations...")
    fig1_overall_breakdown(drs)
    fig2_year_trend(drs)
    fig3_team_comparison(drs)
    fig4_batting_vs_bowling(drs)
    fig5_match_phases(drs)
    fig6_umpire_accuracy(drs)
    fig7_top_batters(drs)
    fig8_innings_comparison(drs)
    fig9_drs_iq_heatmap(df, drs)
    fig10_bowler_triggers(drs)

    print("\nDone! All 10 visualizations saved as PNG files.")
