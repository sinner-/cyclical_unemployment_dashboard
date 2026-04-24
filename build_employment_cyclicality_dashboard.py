# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pandas",
#   "numpy",
#   "openpyxl",
#   "plotly"
# ]
# ///

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

import identify_employment_cyclical_sectors as identify


CLASSIFICATION_COLORS = {
    "Cyclical": "#c44536",
    "Mildly cyclical": "#2f7f95",
    "Stable": "#4f7d45",
}
CLASSIFICATION_ORDER = ["Cyclical", "Mildly cyclical", "Stable"]
LEAD_LAG_MIN = -8
LEAD_LAG_MAX = 8
TIME_SERIES_DIV_ID = "quarterly-employment-cycle-chart"


def format_pct(value: object, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "n.a."
    return f"{float(value):,.{digits}f}%"


def format_number(value: object, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "n.a."
    return f"{float(value):,.{digits}f}"


def format_quarter(value: pd.Timestamp | str) -> str:
    timestamp = pd.Timestamp(value)
    return str(timestamp.to_period("Q-DEC"))


def lead_lag_label(quarters: int) -> str:
    if quarters > 0:
        return f"+{quarters}Q lead"
    if quarters < 0:
        return f"{quarters}Q lag"
    return "0Q unshifted"


def shift_quarter(timestamp: pd.Timestamp, quarters: int) -> pd.Timestamp:
    return (pd.Period(timestamp, freq="Q-DEC") + quarters).to_timestamp(how="end").normalize()


def require_file(path: Path, purpose: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {purpose}: {path}. Run identify_employment_cyclical_sectors.py first.")
    return path


def load_selection(selection_path: Path) -> dict[str, object]:
    require_file(selection_path, "sector selection JSON")
    return json.loads(selection_path.read_text(encoding="utf-8"))


def load_scores(scores_path: Path) -> pd.DataFrame:
    require_file(scores_path, "sector scores CSV")
    scores = pd.read_csv(scores_path)
    required_columns = {
        "sector",
        "classification",
        "cyclicality_score",
        "latest_share_pct",
        "expansion_avg_yoy_pct",
        "recession_avg_yoy_pct",
        "expansion_recession_spread_pct",
        "contraction_frequency_pct",
        "max_noncontraction_streak_quarters",
        "avg_peak_to_trough_decline_pct",
        "avg_lead_quarters",
        "avg_capped_loss_contribution_pct",
    }
    missing = sorted(required_columns - set(scores.columns))
    if missing:
        raise ValueError(f"Sector scores CSV is missing required columns: {', '.join(missing)}")
    return scores


def selected_episode_summary(
    panel: pd.DataFrame,
    selected_sectors: list[str],
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
    *,
    min_total_loss_pct: float,
) -> pd.DataFrame:
    basket = panel[selected_sectors].sum(axis=1).rename("Cyclical basket")
    rest = (panel["Total"] - basket).rename("Rest of employment")
    rows: list[dict[str, float | str]] = []

    for start, end in intervals:
        total_window = panel["Total"].loc[(panel.index >= start) & (panel.index <= end)]
        basket_window = basket.loc[(basket.index >= start) & (basket.index <= end)]
        rest_window = rest.loc[(rest.index >= start) & (rest.index <= end)]
        if total_window.empty or basket_window.empty or rest_window.empty:
            continue

        total_loss = max(float(total_window.iloc[0] - total_window.min()), 0.0)
        basket_loss = max(float(basket_window.iloc[0] - basket_window.min()), 0.0)
        rest_loss = max(float(rest_window.iloc[0] - rest_window.min()), 0.0)
        total_loss_pct = (total_loss / float(total_window.iloc[0])) * 100.0
        contribution = (
            (basket_loss / total_loss) * 100.0
            if total_loss_pct >= min_total_loss_pct and total_loss > 0.0
            else np.nan
        )

        rows.append(
            {
                "recession": f"{format_quarter(start)} to {format_quarter(end)}",
                "quarters": (pd.Period(end, "Q-DEC") - pd.Period(start, "Q-DEC")).n + 1,
                "total_loss_000": total_loss,
                "cyclical_loss_000": basket_loss,
                "rest_loss_000": rest_loss,
                "cyclical_contribution_pct": contribution,
            }
        )

    return pd.DataFrame(rows)


def add_recession_shading(
    figure: go.Figure,
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
    *,
    fillcolor: str = "rgba(96, 108, 122, 0.14)",
) -> None:
    for start, end in intervals:
        figure.add_vrect(
            x0=start,
            x1=end,
            fillcolor=fillcolor,
            line_width=0,
            layer="below",
        )


def build_score_figure(scores: pd.DataFrame) -> go.Figure:
    ordered = scores.sort_values("cyclicality_score", ascending=True)
    colors = ordered["classification"].map(CLASSIFICATION_COLORS)

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=ordered["cyclicality_score"],
            y=ordered["sector"],
            orientation="h",
            marker={"color": colors},
            showlegend=False,
            customdata=np.stack(
                [
                    ordered["classification"],
                    ordered["latest_share_pct"],
                    ordered["expansion_recession_spread_pct"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "%{y}<br>"
                "classification: %{customdata[0]}<br>"
                "score: %{x:.1f}<br>"
                "latest share: %{customdata[1]:.1f}%<br>"
                "expansion/recession spread: %{customdata[2]:+.1f} pp"
                "<extra></extra>"
            ),
        )
    )
    for name in CLASSIFICATION_ORDER:
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 11, "color": CLASSIFICATION_COLORS[name]},
                name=name,
                showlegend=True,
            )
        )
    figure.update_layout(
        title="Empirical Cyclicality Score by Industry",
        template="plotly_white",
        height=620,
        margin={"l": 260, "r": 40, "t": 70, "b": 55},
        legend={"orientation": "h", "x": 0.0, "y": 1.08},
        xaxis_title="Composite score, higher = more cyclical",
        yaxis_title=None,
    )
    figure.update_xaxes(range=[0, max(100, ordered["cyclicality_score"].max() * 1.08)])
    return figure


def build_expansion_recession_figure(scores: pd.DataFrame) -> go.Figure:
    ordered = scores.sort_values("expansion_recession_spread_pct", ascending=True)
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=ordered["expansion_avg_yoy_pct"],
            y=ordered["sector"],
            orientation="h",
            name="Expansion average",
            marker={"color": "#3274a1"},
            hovertemplate="%{y}<br>expansion average: %{x:.1f}%<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=ordered["recession_avg_yoy_pct"],
            y=ordered["sector"],
            orientation="h",
            name="Recession average",
            marker={"color": "#d9822b"},
            hovertemplate="%{y}<br>recession average: %{x:.1f}%<extra></extra>",
        )
    )
    figure.add_vline(x=0, line={"color": "#6b7280", "dash": "dot", "width": 1})
    figure.update_layout(
        title="Average YoY Employment Growth: Expansions vs GDP-per-capita Recessions",
        template="plotly_white",
        barmode="group",
        height=650,
        margin={"l": 260, "r": 40, "t": 75, "b": 55},
        legend={"orientation": "h", "x": 0.0, "y": 1.08},
        xaxis_title="YoY employment growth",
        yaxis_title=None,
    )
    return figure


def build_contraction_figure(scores: pd.DataFrame) -> go.Figure:
    scores = scores.copy()
    scores["max_noncontraction_streak_years"] = scores["max_noncontraction_streak_quarters"] / 4.0
    ordered = scores.sort_values("contraction_frequency_pct", ascending=True)
    colors = ordered["classification"].map(CLASSIFICATION_COLORS)

    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.08,
        subplot_titles=[
            "Negative YoY Growth Frequency",
            "Longest Non-Contraction Streak",
        ],
    )
    figure.add_trace(
        go.Bar(
            x=ordered["contraction_frequency_pct"],
            y=ordered["sector"],
            orientation="h",
            marker={
                "color": colors,
            },
            customdata=np.stack(
                [
                    ordered["classification"],
                    ordered["latest_share_pct"],
                    ordered["avg_peak_to_trough_decline_pct"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "%{y}<br>"
                "classification: %{customdata[0]}<br>"
                "negative YoY quarters: %{x:.1f}%<br>"
                "latest share: %{customdata[1]:.1f}%<br>"
                "avg recession drawdown: %{customdata[2]:.1f}%"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=ordered["max_noncontraction_streak_years"],
            y=ordered["sector"],
            orientation="h",
            marker={"color": colors},
            customdata=np.stack(
                [
                    ordered["classification"],
                    ordered["max_noncontraction_streak_quarters"],
                    ordered["latest_share_pct"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "%{y}<br>"
                "classification: %{customdata[0]}<br>"
                "max non-contraction streak: %{customdata[1]:.0f} quarters<br>"
                "latest share: %{customdata[2]:.1f}%"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    figure.update_layout(
        title="Contraction Frequency and Stability Streaks",
        template="plotly_white",
        height=650,
        margin={"l": 260, "r": 45, "t": 90, "b": 65},
        showlegend=False,
    )
    figure.update_xaxes(title_text="Share of quarters", ticksuffix="%", row=1, col=1)
    figure.update_xaxes(title_text="Years", row=1, col=2)
    figure.update_yaxes(title_text=None, row=1, col=1)
    return figure


def build_timeseries_figure(
    panel: pd.DataFrame,
    selected_sectors: list[str],
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> go.Figure:
    total_yoy = (panel["Total"].pct_change(4) * 100.0).dropna()
    basket = panel[selected_sectors].sum(axis=1)
    basket_yoy = (basket.pct_change(4) * 100.0).dropna()
    aligned = pd.concat(
        [total_yoy.rename("Total employment"), basket_yoy.rename("Selected cyclical basket")],
        axis=1,
        join="inner",
    ).dropna()

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=aligned.index,
            y=aligned["Total employment"],
            mode="lines",
            name="Total employment",
            line={"color": "#1f2937", "width": 2.6},
            hovertemplate="%{x|%Y-Q%q}<br>%{y:.1f}%<extra>%{fullData.name}</extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=aligned.index,
            y=aligned["Selected cyclical basket"],
            mode="lines",
            name=f"Selected cyclical basket ({lead_lag_label(0)})",
            line={"color": "#c44536", "width": 3.2},
            customdata=[
                [format_quarter(timestamp), format_quarter(timestamp), lead_lag_label(0)]
                for timestamp in aligned.index
            ],
            hovertemplate=(
                "plotted %{customdata[0]}<br>"
                "source %{customdata[1]}<br>"
                "%{y:.1f}% YoY<br>"
                "%{customdata[2]}"
                "<extra>%{fullData.name}</extra>"
            ),
        )
    )
    figure.add_hline(y=0.0, line={"color": "#6b7280", "width": 1, "dash": "dot"})
    add_recession_shading(figure, intervals)
    figure.update_layout(
        title="Quarterly Industry Employment vs Data-Selected Cyclical Basket",
        template="plotly_white",
        height=530,
        hovermode="x unified",
        margin={"l": 75, "r": 40, "t": 75, "b": 60},
        legend={"orientation": "h", "x": 0.0, "y": 1.08},
        xaxis_title="Quarter",
        yaxis_title="YoY employment growth",
    )
    shifted_dates = [
        shift_quarter(timestamp, shift)
        for timestamp in basket_yoy.index
        for shift in (LEAD_LAG_MIN, LEAD_LAG_MAX)
    ]
    x_min = min([aligned.index.min(), *shifted_dates])
    x_max = max([aligned.index.max(), *shifted_dates])
    figure.update_xaxes(range=[x_min, x_max])
    figure.update_yaxes(ticksuffix="%")
    return figure


def build_timeseries_lead_lag_payload(panel: pd.DataFrame, selected_sectors: list[str]) -> dict[str, object]:
    basket = panel[selected_sectors].sum(axis=1)
    basket_yoy = (basket.pct_change(4) * 100.0).dropna()
    payload: dict[str, object] = {}

    for shift in range(LEAD_LAG_MIN, LEAD_LAG_MAX + 1):
        shifted_dates = [shift_quarter(timestamp, shift) for timestamp in basket_yoy.index]
        label = lead_lag_label(shift)
        payload[str(shift)] = {
            "x": [timestamp.date().isoformat() for timestamp in shifted_dates],
            "y": [float(value) for value in basket_yoy.values],
            "customdata": [
                [format_quarter(shifted), format_quarter(source), label]
                for shifted, source in zip(shifted_dates, basket_yoy.index)
            ],
            "name": f"Selected cyclical basket ({label})",
            "setting": label,
        }

    return payload


def build_recession_table_figure(episode_summary: pd.DataFrame) -> go.Figure:
    display = episode_summary.copy()
    if display.empty:
        display = pd.DataFrame(
            [
                {
                    "recession": "No overlapping recessions",
                    "quarters": "",
                    "total_loss_000": np.nan,
                    "cyclical_loss_000": np.nan,
                    "rest_loss_000": np.nan,
                    "cyclical_contribution_pct": np.nan,
                }
            ]
        )
    display["total_loss_000"] = display["total_loss_000"].map(lambda value: format_number(value, 1))
    display["cyclical_loss_000"] = display["cyclical_loss_000"].map(lambda value: format_number(value, 1))
    display["rest_loss_000"] = display["rest_loss_000"].map(lambda value: format_number(value, 1))
    display["cyclical_contribution_pct"] = display["cyclical_contribution_pct"].map(
        lambda value: format_pct(value, 1)
    )

    figure = go.Figure(
        data=[
            go.Table(
                header={
                    "values": [
                        "GDP-pc recession",
                        "Qtrs",
                        "Total loss (000)",
                        "Cyclical loss (000)",
                        "Rest loss (000)",
                        "Cyclical share",
                    ],
                    "fill_color": "#243447",
                    "font": {"color": "white", "size": 13},
                    "align": "left",
                    "height": 32,
                },
                cells={
                    "values": [
                        display["recession"],
                        display["quarters"],
                        display["total_loss_000"],
                        display["cyclical_loss_000"],
                        display["rest_loss_000"],
                        display["cyclical_contribution_pct"],
                    ],
                    "fill_color": [["#ffffff", "#f4f6f8"] * (len(display) // 2 + 1)],
                    "font": {"color": "#1f2937", "size": 12},
                    "align": "left",
                    "height": 28,
                },
                columnwidth=[2.0, 0.55, 1.05, 1.18, 1.0, 1.0],
            )
        ]
    )
    figure.update_layout(
        title="Selected-Basket Job Losses During GDP-per-capita Recessions",
        template="plotly_white",
        height=max(360, 120 + len(display) * 31),
        margin={"l": 20, "r": 20, "t": 75, "b": 25},
    )
    return figure


def sector_rank_table_html(scores: pd.DataFrame) -> str:
    display = scores.sort_values("cyclicality_score", ascending=False).copy()
    columns = [
        "sector",
        "classification",
        "cyclicality_score",
        "latest_share_pct",
        "expansion_recession_spread_pct",
        "contraction_frequency_pct",
        "avg_peak_to_trough_decline_pct",
        "avg_lead_quarters",
    ]
    headers = [
        "Ranked sector",
        "Class",
        "Score",
        "Latest share",
        "Spread",
        "Contraction freq.",
        "Avg drawdown",
        "Lead qtrs",
    ]
    rows = []
    for _, row in display[columns].iterrows():
        class_name = str(row["classification"])
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(row['sector']))}</td>"
            f"<td><span class=\"badge {class_name.lower().replace(' ', '-')}\">{html.escape(class_name)}</span></td>"
            f"<td>{format_number(row['cyclicality_score'], 1)}</td>"
            f"<td>{format_pct(row['latest_share_pct'], 1)}</td>"
            f"<td>{format_number(row['expansion_recession_spread_pct'], 1)} pp</td>"
            f"<td>{format_pct(row['contraction_frequency_pct'], 1)}</td>"
            f"<td>{format_pct(row['avg_peak_to_trough_decline_pct'], 1)}</td>"
            f"<td>{format_number(row['avg_lead_quarters'], 1)}</td>"
            "</tr>"
        )

    header_html = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    return (
        "<div class=\"table-wrap\">"
        "<table class=\"rank-table\">"
        f"<thead><tr>{header_html}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
        "</div>"
    )


def kpi_card(label: str, value: str, detail: str) -> str:
    return (
        "<div class=\"kpi\">"
        f"<div class=\"kpi-label\">{html.escape(label)}</div>"
        f"<div class=\"kpi-value\">{html.escape(value)}</div>"
        f"<div class=\"kpi-detail\">{html.escape(detail)}</div>"
        "</div>"
    )


def figure_div(figure: go.Figure, *, include_plotlyjs: bool, div_id: str | None = None) -> str:
    return pio.to_html(
        figure,
        include_plotlyjs=include_plotlyjs,
        full_html=False,
        config={"displayModeBar": False, "responsive": True},
        div_id=div_id,
    )


def timeseries_controls_html(payload: dict[str, object]) -> str:
    payload_json = json.dumps(payload)
    return f"""
      <div class="chart-controls">
        <label class="toggle-control">
          <input id="basket-visible-toggle" type="checkbox" checked>
          <span>Show cyclical basket</span>
        </label>
        <label class="range-control" for="basket-lead-lag-slider">
          <span>Basket lead/lag</span>
          <input id="basket-lead-lag-slider" type="range" min="{LEAD_LAG_MIN}" max="{LEAD_LAG_MAX}" step="1" value="0">
        </label>
        <div class="lead-lag-readout" id="basket-lead-lag-readout">0Q unshifted</div>
        <div class="lead-lag-note">+NQ shifts the basket forward so earlier cyclical movement can be compared with later total employment; -NQ shifts it back.</div>
      </div>
      <script>
        (() => {{
          const chartId = {json.dumps(TIME_SERIES_DIV_ID)};
          const leadLagData = {payload_json};
          const slider = document.getElementById("basket-lead-lag-slider");
          const toggle = document.getElementById("basket-visible-toggle");
          const readout = document.getElementById("basket-lead-lag-readout");
          const hoverTemplate = "plotted %{{customdata[0]}}<br>source %{{customdata[1]}}<br>%{{y:.1f}}% YoY<br>%{{customdata[2]}}<extra>%{{fullData.name}}</extra>";

          function applyBasketSetting() {{
            const setting = slider.value;
            const series = leadLagData[setting];
            const visible = toggle.checked ? true : false;
            readout.textContent = series.setting;
            Plotly.restyle(
              chartId,
              {{
                x: [series.x],
                y: [series.y],
                customdata: [series.customdata],
                name: [series.name],
                hovertemplate: [hoverTemplate],
                visible: [visible]
              }},
              [1]
            );
          }}

          slider.addEventListener("input", applyBasketSetting);
          toggle.addEventListener("change", applyBasketSetting);
          window.addEventListener("load", applyBasketSetting);
        }})();
      </script>
    """


def build_html(
    *,
    selection: dict[str, object],
    scores: pd.DataFrame,
    panel: pd.DataFrame,
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
    episode_summary: pd.DataFrame,
) -> str:
    selected_sectors = list(selection["selected_cyclical_sectors"])
    latest_date = pd.Timestamp(selection["latest"]["date"])  # type: ignore[index]
    latest = selection["latest"]  # type: ignore[assignment]
    selected_label = ", ".join(selected_sectors)
    current_recession = "Yes" if latest["gdp_per_capita_recession_flag"] else "No"  # type: ignore[index]

    kpis = "".join(
        [
            kpi_card(
                "Total employment",
                f"{float(latest['total_employment_000']) / 1000.0:,.2f}m",
                f"Latest quarter: {format_quarter(latest_date)}",
            ),
            kpi_card(
                "Cyclical basket share",
                format_pct(latest["cyclical_share_pct"], 1),  # type: ignore[index]
                f"{len(selected_sectors)} sectors selected by score",
            ),
            kpi_card(
                "Cyclical basket YoY",
                format_pct(latest["cyclical_yoy_pct"], 1),  # type: ignore[index]
                "Selected sectors, 4-quarter growth",
            ),
            kpi_card(
                "Total employment YoY",
                format_pct(latest["total_yoy_pct"], 1),  # type: ignore[index]
                "All ANZSIC industry divisions",
            ),
            kpi_card(
                "GDP-pc recession",
                current_recession,
                "Two or more negative QoQ quarters",
            ),
        ]
    )

    score_div = figure_div(build_score_figure(scores), include_plotlyjs=True)
    spread_div = figure_div(build_expansion_recession_figure(scores), include_plotlyjs=False)
    contraction_div = figure_div(build_contraction_figure(scores), include_plotlyjs=False)
    timeseries_payload = build_timeseries_lead_lag_payload(panel, selected_sectors)
    timeseries_div = figure_div(
        build_timeseries_figure(panel, selected_sectors, intervals),
        include_plotlyjs=False,
        div_id=TIME_SERIES_DIV_ID,
    )
    timeseries_controls = timeseries_controls_html(timeseries_payload)
    recession_table_div = figure_div(build_recession_table_figure(episode_summary), include_plotlyjs=False)
    rank_table = sector_rank_table_html(scores)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Australia Employment Cyclicality Dashboard</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #1f2937;
      --muted: #5f6b7a;
      --line: #d7dde5;
      --panel: #ffffff;
      --page: #f5f7fa;
      --cyclical: #c44536;
      --mild: #2f7f95;
      --stable: #4f7d45;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--page);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.45;
    }}
    .wrap {{
      width: min(1380px, calc(100vw - 42px));
      margin: 0 auto;
      padding: 28px 0 44px;
    }}
    header {{
      border-bottom: 1px solid var(--line);
      padding-bottom: 18px;
      margin-bottom: 18px;
    }}
    h1 {{
      margin: 0 0 7px;
      font-size: 30px;
      line-height: 1.15;
      letter-spacing: 0;
    }}
    .subtitle {{
      max-width: 1060px;
      color: var(--muted);
      font-size: 15px;
    }}
    .basket {{
      margin-top: 10px;
      font-size: 14px;
      color: #374151;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin: 18px 0;
    }}
    .kpi, .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 6px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi {{
      padding: 14px 15px;
      min-height: 112px;
    }}
    .kpi-label {{
      color: var(--muted);
      font-size: 12px;
      font-weight: 650;
      text-transform: uppercase;
      letter-spacing: 0;
    }}
    .kpi-value {{
      font-size: 26px;
      font-weight: 720;
      margin-top: 8px;
      letter-spacing: 0;
    }}
    .kpi-detail {{
      color: var(--muted);
      font-size: 12px;
      margin-top: 7px;
    }}
    .panel {{
      padding: 12px 12px 4px;
      margin: 14px 0;
      overflow: hidden;
    }}
    .chart-controls {{
      display: grid;
      grid-template-columns: auto minmax(320px, 1fr) 110px;
      gap: 12px 16px;
      align-items: center;
      padding: 12px 18px 4px;
      color: #374151;
      font-size: 13px;
    }}
    .toggle-control, .range-control {{
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 650;
    }}
    .toggle-control input {{
      width: 16px;
      height: 16px;
      accent-color: var(--cyclical);
    }}
    .range-control input {{
      width: min(420px, 100%);
      accent-color: var(--cyclical);
    }}
    .lead-lag-readout {{
      border: 1px solid var(--line);
      border-radius: 4px;
      padding: 5px 8px;
      text-align: center;
      background: #f8fafc;
      font-weight: 700;
      color: #1f2937;
      white-space: nowrap;
    }}
    .lead-lag-note {{
      grid-column: 1 / -1;
      color: var(--muted);
      font-size: 12px;
    }}
    .table-panel {{
      padding: 18px;
    }}
    .table-title {{
      margin: 0 0 12px;
      font-size: 18px;
      font-weight: 700;
    }}
    .table-wrap {{
      overflow-x: auto;
    }}
    .rank-table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 980px;
      font-size: 13px;
    }}
    .rank-table th {{
      background: #243447;
      color: white;
      padding: 9px 10px;
      text-align: left;
      font-weight: 650;
    }}
    .rank-table td {{
      border-bottom: 1px solid var(--line);
      padding: 8px 10px;
      vertical-align: middle;
    }}
    .badge {{
      display: inline-block;
      border-radius: 4px;
      padding: 3px 7px;
      color: white;
      font-size: 12px;
      font-weight: 650;
      white-space: nowrap;
    }}
    .badge.cyclical {{ background: var(--cyclical); }}
    .badge.mildly-cyclical {{ background: var(--mild); }}
    .badge.stable {{ background: var(--stable); }}
    footer {{
      color: var(--muted);
      font-size: 12px;
      margin-top: 20px;
    }}
    @media (max-width: 980px) {{
      .wrap {{ width: min(100vw - 24px, 1380px); padding-top: 18px; }}
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .chart-controls {{ grid-template-columns: 1fr; }}
      h1 {{ font-size: 24px; }}
    }}
    @media (max-width: 620px) {{
      .kpi-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main class="wrap">
    <header>
      <h1>Australia Employment Cyclicality Dashboard</h1>
      <div class="subtitle">
        Industry cyclicality is selected from the data, not pre-assumed. Sectors are ranked using expansion/recession growth gaps,
        contraction frequency, stability streaks, recession drawdowns, peak lead times, and job-loss contribution.
      </div>
      <div class="basket"><strong>Data-selected cyclical basket:</strong> {html.escape(selected_label)}</div>
    </header>

    <section class="kpi-grid">{kpis}</section>

    <section class="panel">{score_div}</section>
    <section class="panel table-panel">
      <div class="table-title">Sector Selection Audit</div>
      {rank_table}
    </section>
    <section class="panel">{spread_div}</section>
    <section class="panel">{contraction_div}</section>
    <section class="panel">{timeseries_controls}{timeseries_div}</section>
    <section class="panel">{recession_table_div}</section>

    <footer>
      Sources: ABS Labour Force Table 04 industry employment and ABS National Accounts GDP per capita.
      Recession shading follows the GDP-per-capita rule used in this repository.
    </footer>
  </main>
</body>
</html>
"""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an interactive HTML dashboard from empirically selected Australian cyclical employment sectors."
    )
    parser.add_argument("--industry-workbook", type=Path, default=Path("6291004.xlsx"))
    parser.add_argument("--gdp-workbook", type=Path, default=Path("5206001_Key_Aggregates.xlsx"))
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("employment_cyclicality_sector_scores.csv"),
        help="CSV produced by identify_employment_cyclical_sectors.py.",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path("employment_cyclicality_selection.json"),
        help="JSON produced by identify_employment_cyclical_sectors.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("employment_cyclicality_dashboard.html"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    selection = load_selection(args.selection.resolve())
    scores = load_scores(args.scores.resolve())
    selected_sectors = list(selection["selected_cyclical_sectors"])
    parameters = selection.get("parameters", {})
    min_total_loss_pct = float(parameters.get("min_total_loss_pct", 0.25))

    panel = identify.load_industry_employment(args.industry_workbook.resolve())
    missing_selected = sorted(set(selected_sectors) - set(panel.columns))
    if missing_selected:
        raise ValueError(f"Selected sectors are missing from the industry workbook: {', '.join(missing_selected)}")

    gdp_per_capita = identify.load_gdp_per_capita(args.gdp_workbook.resolve())
    _, recession_flag = identify.build_gdp_per_capita_recession_flag(gdp_per_capita)
    intervals = identify.build_recession_intervals(
        recession_flag,
        sample_start=panel.index.min(),
        sample_end=panel.index.max(),
    )
    episode_summary = selected_episode_summary(
        panel,
        selected_sectors,
        intervals,
        min_total_loss_pct=min_total_loss_pct,
    )

    html_text = build_html(
        selection=selection,
        scores=scores,
        panel=panel,
        intervals=intervals,
        episode_summary=episode_summary,
    )

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")

    print(f"Wrote {output_path}")
    print("Selected cyclical basket: " + ", ".join(selected_sectors))
    print(
        f"Latest cyclical share: {float(selection['latest']['cyclical_share_pct']):.2f}%"
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
