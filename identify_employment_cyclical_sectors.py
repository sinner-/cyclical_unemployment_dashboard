# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pandas",
#   "numpy",
#   "openpyxl"
# ]
# ///

from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from openpyxl import load_workbook


INDUSTRY_TOTAL_LABEL = "Employed total ;"
INDUSTRY_EMPLOYED_SUFFIX = " ; Employed total ;"
GDP_PER_CAPITA_LABEL = "GDP per capita: Chain volume measures ;"
DEFAULT_SERIES_TYPE = "Seasonally Adjusted"


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).replace("\n", " ").split())


def convert_abs_date(raw_value: object, frequency: str) -> pd.Timestamp:
    if isinstance(raw_value, datetime):
        timestamp = pd.Timestamp(raw_value)
    elif isinstance(raw_value, date):
        timestamp = pd.Timestamp(raw_value)
    elif isinstance(raw_value, (int, float, np.integer, np.floating)):
        timestamp = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(raw_value), unit="D")
    else:
        timestamp = pd.Timestamp(raw_value)

    normalized_frequency = normalize_text(frequency)
    if normalized_frequency == "Quarter":
        return timestamp.to_period("Q-DEC").to_timestamp(how="end").normalize()
    if normalized_frequency == "Month":
        return timestamp.to_period("M").to_timestamp(how="end").normalize()
    raise ValueError(f"Unsupported ABS frequency {frequency!r}.")


def clean_sector_name(label: str) -> str:
    normalized = normalize_text(label)
    if normalized == INDUSTRY_TOTAL_LABEL:
        return "Total"
    if normalized.endswith(INDUSTRY_EMPLOYED_SUFFIX):
        normalized = normalized[: -len(INDUSTRY_EMPLOYED_SUFFIX)]
    return normalized.strip(" ;")


def load_abs_data1_series(
    workbook_path: Path,
    *,
    series_type: str = DEFAULT_SERIES_TYPE,
    labels: Iterable[str] | None = None,
) -> dict[str, pd.Series]:
    if not workbook_path.exists():
        raise FileNotFoundError(f"Required workbook not found: {workbook_path}")

    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        if "Data1" not in workbook.sheetnames:
            raise ValueError(f"Workbook is missing required sheet 'Data1': {workbook_path}")

        worksheet = workbook["Data1"]
        metadata_rows = list(worksheet.iter_rows(min_row=1, max_row=10, values_only=True))
        if len(metadata_rows) != 10:
            raise ValueError(f"Workbook metadata rows are incomplete: {workbook_path}")

        label_row = metadata_rows[0]
        series_type_row = metadata_rows[2]
        frequency_row = metadata_rows[4]
        requested_labels = {normalize_text(label) for label in labels} if labels else None
        selected_columns: list[dict[str, object]] = []

        for column_index in range(2, worksheet.max_column + 1):
            label = normalize_text(label_row[column_index - 1])
            current_type = normalize_text(series_type_row[column_index - 1])
            if current_type != normalize_text(series_type):
                continue
            if requested_labels is not None and label not in requested_labels:
                continue
            selected_columns.append(
                {
                    "label": label,
                    "column_index": column_index,
                    "frequency": normalize_text(frequency_row[column_index - 1]),
                    "points": [],
                }
            )

        if requested_labels is not None:
            found = {str(column["label"]) for column in selected_columns}
            missing = sorted(requested_labels - found)
            if missing:
                missing_text = ", ".join(missing)
                raise ValueError(
                    f"Missing required {series_type} series in {workbook_path.name}: {missing_text}"
                )

        for row in worksheet.iter_rows(min_row=11, values_only=True):
            raw_date = row[0]
            if raw_date is None:
                continue
            for selected in selected_columns:
                raw_value = row[int(selected["column_index"]) - 1]
                if raw_value in (None, ""):
                    continue
                timestamp = convert_abs_date(raw_date, str(selected["frequency"]))
                selected["points"].append((timestamp, float(raw_value)))

        loaded: dict[str, pd.Series] = {}
        for selected in selected_columns:
            points = selected["points"]
            if not points:
                raise ValueError(
                    f"Series {selected['label']!r} in {workbook_path.name} contains no data."
                )
            index = pd.DatetimeIndex([point[0] for point in points])
            values = [point[1] for point in points]
            series = pd.Series(values, index=index, name=str(selected["label"])).sort_index()
            loaded[str(selected["label"])] = series[~series.index.duplicated(keep="first")]

        return loaded
    finally:
        workbook.close()


def load_industry_employment(workbook_path: Path) -> pd.DataFrame:
    raw_series = load_abs_data1_series(workbook_path)
    selected: dict[str, pd.Series] = {}
    for label, series in raw_series.items():
        if label == INDUSTRY_TOTAL_LABEL or label.endswith(INDUSTRY_EMPLOYED_SUFFIX):
            selected[clean_sector_name(label)] = series

    if "Total" not in selected:
        raise ValueError(f"{workbook_path.name} is missing the total employment series.")

    sector_count = len(selected) - 1
    if sector_count != 19:
        raise ValueError(
            f"Expected 19 industry divisions in {workbook_path.name}, found {sector_count}."
        )

    panel = pd.concat(selected, axis=1).sort_index().dropna(how="any")
    if panel.empty:
        raise ValueError("Industry employment panel is empty after aligning all series.")
    return panel


def load_gdp_per_capita(gdp_workbook: Path) -> pd.Series:
    series = load_abs_data1_series(gdp_workbook, labels=[GDP_PER_CAPITA_LABEL])
    gdp_per_capita = series[GDP_PER_CAPITA_LABEL].rename("GDP per capita")
    if gdp_per_capita.dropna().empty:
        raise ValueError("GDP per capita series is empty.")
    return gdp_per_capita


def build_gdp_per_capita_recession_flag(gdp_per_capita: pd.Series) -> tuple[pd.Series, pd.Series]:
    qoq_growth = (gdp_per_capita.pct_change(1) * 100.0).rename("gdp_per_capita_qoq_pct")
    recession_flag = pd.Series(False, index=qoq_growth.index, name="recession_flag")

    current_run: list[pd.Timestamp] = []
    for timestamp, value in qoq_growth.items():
        if pd.notna(value) and value < 0.0:
            current_run.append(timestamp)
            continue
        if len(current_run) >= 2:
            recession_flag.loc[current_run] = True
        current_run = []

    if len(current_run) >= 2:
        recession_flag.loc[current_run] = True

    return qoq_growth, recession_flag


def build_recession_intervals(
    recession_flag: pd.Series,
    *,
    sample_start: pd.Timestamp,
    sample_end: pd.Timestamp,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    scoped = recession_flag.loc[
        (recession_flag.index >= sample_start) & (recession_flag.index <= sample_end)
    ].fillna(False)

    intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    in_recession = False
    start: pd.Timestamp | None = None
    previous: pd.Timestamp | None = None

    for timestamp, is_recession in scoped.items():
        if bool(is_recession) and not in_recession:
            start = timestamp
            in_recession = True
        elif not bool(is_recession) and in_recession and start is not None and previous is not None:
            intervals.append((start, previous))
            start = None
            in_recession = False
        previous = timestamp

    if in_recession and start is not None and previous is not None:
        intervals.append((start, previous))

    return intervals


def max_noncontraction_streak(yoy_growth: pd.Series) -> int:
    longest = 0
    current = 0
    for value in yoy_growth.dropna():
        if value >= 0.0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def quarter_distance(start: pd.Timestamp, earlier: pd.Timestamp) -> int:
    return (pd.Period(start, freq="Q-DEC") - pd.Period(earlier, freq="Q-DEC")).n


def analyze_recession_episode(
    panel: pd.DataFrame,
    sector: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    lead_lookback_quarters: int,
    min_total_loss_pct: float,
    loss_contribution_cap_pct: float,
) -> dict[str, float | int | str | None]:
    sector_series = panel[sector].dropna()
    total_series = panel["Total"].dropna()
    lookback_start = max(sector_series.index.min(), start - pd.offsets.QuarterEnd(lead_lookback_quarters))

    peak_window = sector_series.loc[(sector_series.index >= lookback_start) & (sector_series.index <= start)]
    if peak_window.empty:
        peak_date = None
        peak_value = np.nan
        trough_value = np.nan
        peak_to_trough_decline_pct = np.nan
        lead_quarters = np.nan
    else:
        peak_date = peak_window.idxmax()
        peak_value = float(peak_window.loc[peak_date])
        trough_window = sector_series.loc[(sector_series.index >= peak_date) & (sector_series.index <= end)]
        trough_value = float(trough_window.min()) if not trough_window.empty else np.nan
        peak_to_trough_decline_pct = (
            ((trough_value / peak_value) - 1.0) * 100.0 if peak_value > 0.0 else np.nan
        )
        lead_quarters = quarter_distance(start, peak_date) if peak_date < start else 0

    sector_recession = sector_series.loc[(sector_series.index >= start) & (sector_series.index <= end)]
    total_recession = total_series.loc[(total_series.index >= start) & (total_series.index <= end)]
    sector_loss = 0.0
    total_loss = 0.0
    raw_loss_contribution_pct = np.nan
    capped_loss_contribution_pct = np.nan

    if not sector_recession.empty and not total_recession.empty:
        sector_loss = max(float(sector_recession.iloc[0] - sector_recession.min()), 0.0)
        total_loss = max(float(total_recession.iloc[0] - total_recession.min()), 0.0)
        total_start = float(total_recession.iloc[0])
        total_loss_pct = (total_loss / total_start) * 100.0 if total_start > 0.0 else 0.0
        if total_loss_pct >= min_total_loss_pct and total_loss > 0.0:
            raw_loss_contribution_pct = (sector_loss / total_loss) * 100.0
            capped_loss_contribution_pct = float(
                np.clip(raw_loss_contribution_pct, 0.0, loss_contribution_cap_pct)
            )

    return {
        "sector": sector,
        "recession_start": start.date().isoformat(),
        "recession_end": end.date().isoformat(),
        "peak_date": peak_date.date().isoformat() if peak_date is not None else None,
        "lead_quarters": lead_quarters,
        "peak_to_trough_decline_pct": peak_to_trough_decline_pct,
        "sector_loss_000": sector_loss,
        "total_loss_000": total_loss,
        "raw_loss_contribution_pct": raw_loss_contribution_pct,
        "capped_loss_contribution_pct": capped_loss_contribution_pct,
    }


def pct_rank_high(values: pd.Series) -> pd.Series:
    if values.notna().sum() == 0:
        return pd.Series(0.0, index=values.index)
    filled = values.fillna(values.min() - 1.0)
    return filled.rank(pct=True, method="average") * 100.0


def pct_rank_low(values: pd.Series) -> pd.Series:
    if values.notna().sum() == 0:
        return pd.Series(0.0, index=values.index)
    filled = values.fillna(values.max() + 1.0)
    return (1.0 - filled.rank(pct=True, method="average")) * 100.0


def classify_sectors(scores: pd.DataFrame, cyclical_share: float, stable_share: float) -> pd.DataFrame:
    ranked = scores.sort_values(["cyclicality_score", "sector"], ascending=[False, True]).copy()
    sector_count = len(ranked)
    cyclical_count = max(1, math.ceil(sector_count * cyclical_share))
    stable_count = max(1, math.ceil(sector_count * stable_share))

    ranked["classification"] = "Mildly cyclical"
    ranked.iloc[:cyclical_count, ranked.columns.get_loc("classification")] = "Cyclical"
    ranked.iloc[-stable_count:, ranked.columns.get_loc("classification")] = "Stable"
    return ranked.sort_values(["cyclicality_score", "sector"], ascending=[False, True])


def build_sector_scores(
    panel: pd.DataFrame,
    recession_flag: pd.Series,
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
    *,
    lead_lookback_quarters: int,
    min_total_loss_pct: float,
    loss_contribution_cap_pct: float,
    cyclical_share: float,
    stable_share: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    yoy_growth = panel.pct_change(4) * 100.0
    aligned = pd.concat([yoy_growth, recession_flag.rename("recession_flag")], axis=1, join="inner")
    aligned = aligned.dropna(subset=[column for column in panel.columns if column != "Total"])
    if aligned.empty or not aligned["recession_flag"].any():
        raise ValueError("No overlapping recession observations are available for sector scoring.")

    sector_rows: list[dict[str, float | int | str]] = []
    episode_rows: list[dict[str, float | int | str | None]] = []
    sector_names = [column for column in panel.columns if column != "Total"]
    latest_date = panel.index.max()
    latest_total = float(panel.loc[latest_date, "Total"])

    for sector in sector_names:
        sector_yoy = yoy_growth[sector]
        expansion_avg = float(aligned.loc[~aligned["recession_flag"], sector].mean())
        recession_avg = float(aligned.loc[aligned["recession_flag"], sector].mean())
        episode_metrics = [
            analyze_recession_episode(
                panel,
                sector,
                start,
                end,
                lead_lookback_quarters=lead_lookback_quarters,
                min_total_loss_pct=min_total_loss_pct,
                loss_contribution_cap_pct=loss_contribution_cap_pct,
            )
            for start, end in intervals
        ]
        episode_rows.extend(episode_metrics)
        episode_frame = pd.DataFrame(episode_metrics)

        sector_rows.append(
            {
                "sector": sector,
                "latest_employment_000": float(panel.loc[latest_date, sector]),
                "latest_share_pct": (float(panel.loc[latest_date, sector]) / latest_total) * 100.0,
                "latest_yoy_pct": float(sector_yoy.dropna().iloc[-1]),
                "expansion_avg_yoy_pct": expansion_avg,
                "recession_avg_yoy_pct": recession_avg,
                "expansion_recession_spread_pct": expansion_avg - recession_avg,
                "contraction_frequency_pct": float((sector_yoy.dropna() < 0.0).mean() * 100.0),
                "max_noncontraction_streak_quarters": max_noncontraction_streak(sector_yoy),
                "avg_peak_to_trough_decline_pct": float(
                    episode_frame["peak_to_trough_decline_pct"].mean()
                ),
                "avg_lead_quarters": float(episode_frame["lead_quarters"].replace(0, np.nan).mean()),
                "avg_capped_loss_contribution_pct": float(
                    episode_frame["capped_loss_contribution_pct"].mean()
                ),
            }
        )

    scores = pd.DataFrame(sector_rows)
    scores["spread_score"] = pct_rank_high(scores["expansion_recession_spread_pct"])
    scores["contraction_score"] = pct_rank_high(scores["contraction_frequency_pct"])
    scores["drawdown_score"] = pct_rank_low(scores["avg_peak_to_trough_decline_pct"])
    scores["streak_score"] = pct_rank_low(scores["max_noncontraction_streak_quarters"])
    scores["lead_score"] = pct_rank_high(scores["avg_lead_quarters"])
    scores["loss_share_score"] = pct_rank_high(scores["avg_capped_loss_contribution_pct"])
    score_columns = [
        "spread_score",
        "contraction_score",
        "drawdown_score",
        "streak_score",
        "lead_score",
        "loss_share_score",
    ]
    scores["cyclicality_score"] = scores[score_columns].mean(axis=1)
    scores = classify_sectors(scores, cyclical_share, stable_share)

    episodes = pd.DataFrame(episode_rows)
    return scores, episodes


def build_recession_episode_summary(
    panel: pd.DataFrame,
    gdp_qoq_growth: pd.Series,
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for start, end in intervals:
        total_window = panel["Total"].loc[(panel.index >= start) & (panel.index <= end)]
        gdp_window = gdp_qoq_growth.loc[(gdp_qoq_growth.index >= start) & (gdp_qoq_growth.index <= end)]
        if total_window.empty:
            continue
        start_total = float(total_window.iloc[0])
        trough_total = float(total_window.min())
        loss = max(start_total - trough_total, 0.0)
        rows.append(
            {
                "recession_start": start.date().isoformat(),
                "recession_end": end.date().isoformat(),
                "quarters": quarter_distance(end, start) + 1,
                "total_start_000": start_total,
                "total_trough_000": trough_total,
                "total_loss_000": loss,
                "total_loss_pct": (loss / start_total) * 100.0 if start_total > 0.0 else 0.0,
                "min_gdp_per_capita_qoq_pct": float(gdp_window.min()) if not gdp_window.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_outputs(
    scores: pd.DataFrame,
    sector_episode_details: pd.DataFrame,
    recession_episodes: pd.DataFrame,
    panel: pd.DataFrame,
    recession_flag: pd.Series,
    *,
    industry_workbook: Path,
    gdp_workbook: Path,
    scores_output: Path,
    episode_output: Path,
    selection_output: Path,
    sector_episode_output: Path,
    parameters: dict[str, float | int | str],
) -> None:
    scores_output.parent.mkdir(parents=True, exist_ok=True)
    episode_output.parent.mkdir(parents=True, exist_ok=True)
    selection_output.parent.mkdir(parents=True, exist_ok=True)
    sector_episode_output.parent.mkdir(parents=True, exist_ok=True)

    scores.to_csv(scores_output, index=False)
    recession_episodes.to_csv(episode_output, index=False)
    sector_episode_details.to_csv(sector_episode_output, index=False)

    cyclical_sectors = scores.loc[scores["classification"] == "Cyclical", "sector"].tolist()
    latest_date = panel.index.max()
    latest_total = float(panel.loc[latest_date, "Total"])
    cyclical_employment = float(panel.loc[latest_date, cyclical_sectors].sum())
    yoy_growth = panel.pct_change(4) * 100.0
    cyclical_yoy = (panel[cyclical_sectors].sum(axis=1).pct_change(4) * 100.0).dropna()
    latest_recession_flag = bool(
        recession_flag.reindex([latest_date]).fillna(False).iloc[0]
        if latest_date in recession_flag.index
        else False
    )

    selection = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "industry_workbook": str(industry_workbook),
        "gdp_workbook": str(gdp_workbook),
        "scores_output": str(scores_output),
        "recession_episodes_output": str(episode_output),
        "sector_episode_details_output": str(sector_episode_output),
        "sample_start": panel.index.min().date().isoformat(),
        "sample_end": latest_date.date().isoformat(),
        "sector_count": int(len(scores)),
        "recession_observation_count": int(recession_flag.sum()),
        "parameters": parameters,
        "selected_cyclical_sectors": cyclical_sectors,
        "classification_counts": scores["classification"].value_counts().to_dict(),
        "latest": {
            "date": latest_date.date().isoformat(),
            "total_employment_000": latest_total,
            "cyclical_employment_000": cyclical_employment,
            "cyclical_share_pct": (cyclical_employment / latest_total) * 100.0,
            "cyclical_yoy_pct": float(cyclical_yoy.iloc[-1]) if not cyclical_yoy.empty else None,
            "total_yoy_pct": float(yoy_growth["Total"].dropna().iloc[-1]),
            "gdp_per_capita_recession_flag": latest_recession_flag,
        },
    }
    selection_output.write_text(json.dumps(selection, indent=2), encoding="utf-8")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identify empirically cyclical Australian employment sectors from ABS industry employment data."
    )
    parser.add_argument("--industry-workbook", type=Path, default=Path("6291004.xlsx"))
    parser.add_argument("--gdp-workbook", type=Path, default=Path("5206001_Key_Aggregates.xlsx"))
    parser.add_argument(
        "--scores-output",
        type=Path,
        default=Path("employment_cyclicality_sector_scores.csv"),
    )
    parser.add_argument(
        "--episodes-output",
        type=Path,
        default=Path("employment_cyclicality_recession_episodes.csv"),
    )
    parser.add_argument(
        "--sector-episode-output",
        type=Path,
        default=Path("employment_cyclicality_sector_episode_details.csv"),
    )
    parser.add_argument(
        "--selection-output",
        type=Path,
        default=Path("employment_cyclicality_selection.json"),
    )
    parser.add_argument(
        "--lead-lookback-quarters",
        type=int,
        default=8,
        help="Lookback window for finding sector employment peaks before a recession.",
    )
    parser.add_argument(
        "--min-total-loss-pct",
        type=float,
        default=0.25,
        help="Minimum total employment loss needed to include an episode in job-loss contribution averages.",
    )
    parser.add_argument(
        "--loss-contribution-cap-pct",
        type=float,
        default=200.0,
        help="Cap for sector job-loss contribution percentages used in the composite score.",
    )
    parser.add_argument("--cyclical-share", type=float, default=0.25)
    parser.add_argument("--stable-share", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    industry_workbook = args.industry_workbook.resolve()
    gdp_workbook = args.gdp_workbook.resolve()

    panel = load_industry_employment(industry_workbook)
    gdp_per_capita = load_gdp_per_capita(gdp_workbook)
    gdp_qoq_growth, recession_flag = build_gdp_per_capita_recession_flag(gdp_per_capita)
    intervals = build_recession_intervals(
        recession_flag,
        sample_start=panel.index.min(),
        sample_end=panel.index.max(),
    )
    if not intervals:
        raise ValueError("No GDP per-capita recession episodes overlap the industry employment sample.")

    parameters = {
        "lead_lookback_quarters": args.lead_lookback_quarters,
        "min_total_loss_pct": args.min_total_loss_pct,
        "loss_contribution_cap_pct": args.loss_contribution_cap_pct,
        "cyclical_share": args.cyclical_share,
        "stable_share": args.stable_share,
    }
    scores, sector_episode_details = build_sector_scores(
        panel,
        recession_flag,
        intervals,
        lead_lookback_quarters=args.lead_lookback_quarters,
        min_total_loss_pct=args.min_total_loss_pct,
        loss_contribution_cap_pct=args.loss_contribution_cap_pct,
        cyclical_share=args.cyclical_share,
        stable_share=args.stable_share,
    )
    recession_episodes = build_recession_episode_summary(panel, gdp_qoq_growth, intervals)

    write_outputs(
        scores,
        sector_episode_details,
        recession_episodes,
        panel,
        recession_flag,
        industry_workbook=industry_workbook,
        gdp_workbook=gdp_workbook,
        scores_output=args.scores_output.resolve(),
        episode_output=args.episodes_output.resolve(),
        selection_output=args.selection_output.resolve(),
        sector_episode_output=args.sector_episode_output.resolve(),
        parameters=parameters,
    )

    cyclical = scores.loc[scores["classification"] == "Cyclical", "sector"].tolist()
    latest = panel.index.max().date().isoformat()
    latest_share = panel.loc[panel.index.max(), cyclical].sum() / panel.loc[panel.index.max(), "Total"] * 100.0

    print(f"Loaded 19 industry sectors from {panel.index.min().date()} to {panel.index.max().date()}.")
    print(f"Identified {len(intervals)} GDP per-capita recession episodes overlapping employment data.")
    print(f"Selected cyclical sectors ({latest_share:.1f}% of employment at {latest}):")
    for sector in cyclical:
        score = scores.loc[scores["sector"] == sector, "cyclicality_score"].iloc[0]
        print(f"- {sector}: score={score:.1f}")
    print(f"Wrote {args.scores_output.resolve()}")
    print(f"Wrote {args.episodes_output.resolve()}")
    print(f"Wrote {args.sector_episode_output.resolve()}")
    print(f"Wrote {args.selection_output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from None
