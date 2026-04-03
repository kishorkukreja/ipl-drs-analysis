# IPL DRS Analysis

**Is the Decision Review System actually helpful — or just a time waste?**

Analyzing 872 DRS reviews across 8 IPL seasons (2018–2025) to answer this definitively.

![DRS Breakdown](viz_1_drs_breakdown.png)

## Live Dashboard

**[https://ipl-drs-dashboard-896783833061.us-central1.run.app](https://ipl-drs-dashboard-896783833061.us-central1.run.app)**

Interactive Streamlit dashboard with filters, Plotly charts, and 5 tabbed sections.

## Key Findings

| Metric | Value |
|---|---|
| Total DRS Reviews | **872** |
| Overturned (team wins) | **68.7%** |
| Clear Umpiring Errors Fixed | **470 (53.9%)** |
| Umpire's Call (borderline) | **14.8%** |
| Upheld (umpire was right) | **31.3%** |

### Headline Insights

- **Not 50-50** — Teams are right ~7 out of 10 times when they challenge
- **Bowling teams are smarter** — 75% success vs 59% for batting teams
- **Teams are learning** — Success rate climbed from 64.3% (2018) to 75.2% (2025)
- **470 clear wrong decisions** would have stood without DRS
- **Middle overs peak** — 75.1% success rate in overs 10-14
- **2nd innings more successful** — 72% vs 65% in 1st innings

### DRS IQ Rankings (Smartest DRS Teams)

| Rank | Team | Avg DRS IQ |
|---|---|---|
| 1 | GT | 72.5 |
| 2 | DC | 70.4 |
| 3 | KKR | 69.4 |
| 4 | LSG | 65.7 |
| 5 | PBKS | 65.4 |

*DRS IQ = Success Rate (40%) + Precision (25%) + Discipline (20%) + Activity (15%)*

### Top Bowler DRS Triggers

| Bowler | Reviews | Success Rate |
|---|---|---|
| Rashid Khan | 41 | 80.5% |
| Ravi Bishnoi | 19 | 78.9% |
| Mohammed Siraj | 18 | 77.8% |
| SP Narine | 18 | 77.8% |
| CV Varun | 14 | 100.0% |

## Dashboard Tabs

| Tab | What's Inside |
|---|---|
| **Overview** | Donut breakdown, season trend, verdict |
| **Teams & Roles** | Team success rates, batting vs bowling, match phase, innings |
| **DRS IQ** | Team intelligence heatmap (season x team), overall IQ ranking |
| **Bowler Triggers** | Top bowlers triggering reviews, volume vs success scatter |
| **Deep Dive** | Umpire accuracy, most reviewed batters, dismissal types, match outcome |

## Run Locally

```bash
pip install streamlit pandas plotly numpy
streamlit run drs_dashboard.py
```

## Static Analysis (no Streamlit needed)

```bash
pip install pandas matplotlib seaborn
python drs_analysis.py
```

Generates 10 PNG visualizations in the current directory.

## Deploy to Cloud Run

```bash
gcloud run deploy ipl-drs-dashboard \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 1Gi \
  --port 8080
```

## Data

Ball-by-ball IPL data (2008–2025) with DRS columns: `review_batter`, `team_reviewed`, `review_decision`, `umpire`, `umpires_call`. DRS was introduced in IPL from 2018.

## Verdict

**DRS is definitively helpful.** Nearly 7 out of 10 reviews overturn the on-field decision, 54% are clear errors (not even borderline), and teams are getting better at using it every year. Without DRS, ~600 wrong decisions across 8 seasons would have gone uncorrected.
