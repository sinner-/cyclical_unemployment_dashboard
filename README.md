# Australia Cyclical Employment Dashboard

Standalone `uv run` scripts for identifying empirically cyclical Australian employment sectors and building an interactive HTML dashboard.

The workflow follows the EPB-style idea of letting the employment data identify the cyclical basket first, rather than assuming which industries belong in it. Sector employment comes from ABS industry employment data, while recession windows are defined using real GDP per capita.

## Inputs

Place these ABS workbooks in the project root, or pass custom paths with the script flags:

- `6291004.xlsx` - Labour Force, Australia, Detailed, Table 04: employed persons by ANZSIC industry division, seasonally adjusted quarterly data.
- `5206001_Key_Aggregates.xlsx` - Australian National Accounts, Table 1: key aggregates, including GDP per capita, chain volume measures, seasonally adjusted.

The dashboard is quarterly because the industry-division employment source is quarterly. Headline labour force files such as `6202001.xlsx` are monthly, but they do not contain the industry basket needed for this analysis.

## Run

Identify the cyclical sectors:

```bash
uv run identify_employment_cyclical_sectors.py
```

Build the dashboard:

```bash
uv run build_employment_cyclicality_dashboard.py --output employment_cyclicality_dashboard.html
```

Open `employment_cyclicality_dashboard.html` in a browser.

## Outputs

The identification step writes:

- `employment_cyclicality_sector_scores.csv`
- `employment_cyclicality_recession_episodes.csv`
- `employment_cyclicality_sector_episode_details.csv`
- `employment_cyclicality_selection.json`

The dashboard step writes:

- `employment_cyclicality_dashboard.html`

These are generated artifacts and are ignored by git.

## Method

`identify_employment_cyclical_sectors.py` loads all 19 ANZSIC industry divisions from `6291004.xlsx`, then scores each sector using:

- expansion vs GDP-per-capita recession YoY employment growth
- contraction frequency
- longest streak without YoY contraction
- recession peak-to-trough drawdowns
- lead time from pre-recession employment peak
- capped recession job-loss contribution

The top quartile by composite score is classified as `Cyclical`, the middle group as `Mildly cyclical`, and the bottom quartile as `Stable`.

`build_employment_cyclicality_dashboard.py` consumes the generated score/selection artifacts and builds a self-contained Plotly dashboard. The quarterly total-employment chart includes controls to toggle the selected basket and shift it from `-8Q` to `+8Q` for lead/lag inspection.

## Useful Flags

```bash
uv run identify_employment_cyclical_sectors.py \
  --industry-workbook 6291004.xlsx \
  --gdp-workbook 5206001_Key_Aggregates.xlsx \
  --cyclical-share 0.25 \
  --stable-share 0.25
```

```bash
uv run build_employment_cyclicality_dashboard.py \
  --industry-workbook 6291004.xlsx \
  --gdp-workbook 5206001_Key_Aggregates.xlsx \
  --scores employment_cyclicality_sector_scores.csv \
  --selection employment_cyclicality_selection.json \
  --output employment_cyclicality_dashboard.html
```

## Visual QA

Browser automation is intentionally not part of the project scripts or dependencies. For one-off QA, use disposable tooling outside the repo, for example a throwaway `uv --with playwright` command from `/tmp`, then inspect the generated PNG before considering dashboard changes complete.

Minimum visual checks:

- all charts render and are nonblank
- labels and tables are readable without clipping
- recession shading is visible but not overpowering
- lead/lag controls update the selected basket line and legend
- hiding the basket leaves total employment visible

## Notes

ABS is transitioning Labour Force outputs in 2026. If Table 04 is republished under a new workbook name, keep using the same workbook structure or pass its path with `--industry-workbook`.
