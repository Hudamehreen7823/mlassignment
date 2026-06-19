"""
attendance_engine.py
---------------------
Core logic for converting raw (possibly overlapping/duplicated) Zoom
join/leave log rows into a per-student, per-topic summary containing the
TRUE unique attended minutes, attendance percentage against the host's
total session duration, join latency, and disconnection counts.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import pandas as pd

logger = logging.getLogger("attendance_engine")
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Datetime parsing
# ---------------------------------------------------------------------------

def _to_datetime(series: pd.Series) -> pd.Series:
    """
    Parse a series of timestamp strings robustly. Tries the common Zoom
    export format "MM/DD/YYYY HH:MM:SS AM/PM" first (fast path, no warnings);
    falls back to pandas' flexible 'mixed' parser for any values that don't
    match (covers ISO 8601 and other variants).
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    parsed = pd.to_datetime(series, format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    still_na = parsed.isna() & series.notna()
    if still_na.any():
        parsed.loc[still_na] = pd.to_datetime(
            series[still_na], format="mixed", errors="coerce"
        )
    return parsed


def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Robustly parse 'Join_Time' / 'Leave_Time' columns into pandas Timestamps.
    Handles common Zoom export formats (e.g. "MM/DD/YYYY HH:MM:SS AM/PM",
    ISO 8601, etc.), falling back to dropping rows that simply cannot be
    parsed (with a warning).

    If host-level meeting metadata columns ('Host_Start_Time',
    'Host_End_Time') are present (from a Zoom "Meeting List Details with
    Participants" export), these are parsed too.
    """
    for col in ["Join_Time", "Leave_Time"]:
        df[col] = _to_datetime(df[col])

    for col in ["Host_Start_Time", "Host_End_Time"]:
        if col in df.columns:
            df[col] = _to_datetime(df[col])

    bad_rows = df["Join_Time"].isna() | df["Leave_Time"].isna()
    n_bad = int(bad_rows.sum())
    if n_bad:
        logger.warning(
            "Dropping %d row(s) with unparseable Join/Leave timestamps.", n_bad
        )
        df = df[~bad_rows].copy()

    # Guard against rows where Leave < Join (data entry errors) by swapping.
    swap_mask = df["Leave_Time"] < df["Join_Time"]
    n_swap = int(swap_mask.sum())
    if n_swap:
        logger.warning(
            "Found %d row(s) where Leave_Time precedes Join_Time; swapping values.",
            n_swap,
        )
        df.loc[swap_mask, ["Join_Time", "Leave_Time"]] = df.loc[
            swap_mask, ["Leave_Time", "Join_Time"]
        ].values

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Interval merging
# ---------------------------------------------------------------------------

def merge_intervals(
    intervals: List[Tuple[pd.Timestamp, pd.Timestamp]]
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Merge a list of (start, end) datetime tuples into the minimal set of
    non-overlapping intervals. Adjacent / overlapping intervals are unioned.

    Example:
        [(09:00, 09:30), (09:20, 09:50), (10:00, 10:10)]
        -> [(09:00, 09:50), (10:00, 10:10)]
    """
    if not intervals:
        return []

    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged: List[Tuple[pd.Timestamp, pd.Timestamp]] = [sorted_intervals[0]]

    for start, end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:  # overlap or contiguous -> merge
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))

    return merged


def unique_minutes_from_intervals(
    intervals: List[Tuple[pd.Timestamp, pd.Timestamp]]
) -> float:
    """Sum of durations (in minutes) of a merged interval list."""
    merged = merge_intervals(intervals)
    total_seconds = sum((end - start).total_seconds() for start, end in merged)
    return round(total_seconds / 60.0, 2)


# ---------------------------------------------------------------------------
# Session (host) totals
# ---------------------------------------------------------------------------

def compute_session_totals(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each Topic, derive:
      - Session_Start: the host's session start time (used as the baseline
        for Join_Latency_Minutes).
      - Session_End: the host's session end time.
      - Total_Session_Minutes: the absolute total session duration set by
        the host. This is the denominator for Attendance_Percentage.

    Two strategies are supported:

    1. PREFERRED — Host-metadata mode: if the upload is a Zoom
       "Meeting List Details with Participants" export, it carries
       per-row meeting-level columns ('Host_Start_Time', 'Host_End_Time',
       'Host_Duration_Minutes', plus optionally 'Meeting_ID'). A single
       Topic can span multiple distinct meeting instances (e.g. a short
       reconnect meeting followed by the main class meeting). Each
       distinct instance is identified by (Topic, Meeting_ID,
       Host_Start_Time, Host_End_Time); its host-reported duration is
       taken once, and instance durations are SUMMED per Topic to get the
       absolute total session duration set by the host. Session_Start /
       Session_End span the earliest start to the latest end across all
       instances of that topic.

    2. FALLBACK — Estimation mode: if host metadata columns are absent
       (a simpler/manual attendance export), Session_Start/Session_End are
       estimated as the earliest Join_Time / latest Leave_Time across all
       attendee rows for that topic, and Total_Session_Minutes is the gap
       between them.

    Returns a small dataframe with one row per Topic.
    """
    has_host_meta = {"Host_Start_Time", "Host_End_Time", "Host_Duration_Minutes"}.issubset(
        df.columns
    )

    if has_host_meta:
        instance_keys = ["Topic", "Host_Start_Time", "Host_End_Time"]
        if "Meeting_ID" in df.columns:
            instance_keys.insert(1, "Meeting_ID")

        instances = (
            df.dropna(subset=["Host_Start_Time", "Host_End_Time"])
            .groupby(instance_keys, dropna=False)
            .agg(Instance_Minutes=("Host_Duration_Minutes", "first"))
            .reset_index()
        )

        if not instances.empty:
            grouped = instances.groupby("Topic").agg(
                Session_Start=("Host_Start_Time", "min"),
                Session_End=("Host_End_Time", "max"),
                Total_Session_Minutes=("Instance_Minutes", "sum"),
                Meeting_Instance_Count=("Instance_Minutes", "size"),
            )
            grouped["Total_Session_Minutes"] = grouped["Total_Session_Minutes"].astype(float).round(2)
            logger.info(
                "Using host-reported meeting metadata for session totals "
                "(%d topic(s), %d total meeting instance(s)).",
                len(grouped), int(grouped["Meeting_Instance_Count"].sum()),
            )
            multi = grouped[grouped["Meeting_Instance_Count"] > 1]
            if not multi.empty:
                logger.info(
                    "Topic(s) spanning multiple meeting instances (durations summed): %s",
                    {t: int(c) for t, c in multi["Meeting_Instance_Count"].items()},
                )
        else:
            has_host_meta = False  # fall through to estimation below

    if not has_host_meta:
        logger.info(
            "No host meeting metadata found; estimating session totals from "
            "attendee Join/Leave timestamps."
        )
        grouped = df.groupby("Topic").agg(
            Session_Start=("Join_Time", "min"),
            Session_End=("Leave_Time", "max"),
        )
        grouped["Total_Session_Minutes"] = (
            (grouped["Session_End"] - grouped["Session_Start"]).dt.total_seconds() / 60.0
        ).round(2)

    # Guard against zero-duration sessions (avoid division by zero later)
    zero_mask = grouped["Total_Session_Minutes"] <= 0
    if zero_mask.any():
        logger.warning(
            "Topic(s) %s have a computed session duration of 0; "
            "setting a 1-minute floor to avoid divide-by-zero.",
            list(grouped[zero_mask].index),
        )
        grouped.loc[zero_mask, "Total_Session_Minutes"] = 1.0

    return grouped.reset_index()


# ---------------------------------------------------------------------------
# Per-student summary (the main pipeline entry point)
# ---------------------------------------------------------------------------

def build_student_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse raw (possibly duplicated/overlapping) attendance rows into one
    row per (Email, Topic) containing all derived metrics required for
    eligibility scoring and ML feature engineering:

        - Name, Email, Topic
        - Unique_Minutes        (true merged attendance time)
        - Total_Session_Minutes (host-defined session length for that topic)
        - Attendance_Percentage
        - Join_Latency_Minutes  (first join vs. session start)
        - Disconnection_Count   (raw rows - 1)
        - Raw_Row_Count
    """
    df = parse_datetimes(df.copy())
    session_totals = compute_session_totals(df)
    session_lookup = session_totals.set_index("Topic")

    records = []
    grouped = df.groupby(["Topic", "Email"], dropna=False)

    for (topic, email), group in grouped:
        intervals = list(zip(group["Join_Time"], group["Leave_Time"]))
        unique_minutes = unique_minutes_from_intervals(intervals)

        session_start = session_lookup.loc[topic, "Session_Start"]
        total_session_minutes = session_lookup.loc[topic, "Total_Session_Minutes"]

        first_join = group["Join_Time"].min()
        join_latency = max(0.0, round((first_join - session_start).total_seconds() / 60.0, 2))

        attendance_pct = round((unique_minutes / total_session_minutes) * 100, 2)
        # Cap at 100% to avoid edge-case floating point overshoot
        attendance_pct = min(attendance_pct, 100.0)

        disconnection_count = max(0, len(group) - 1)

        # Use the most frequently occurring display name for this student/topic
        name = group["Name"].mode().iat[0] if not group["Name"].mode().empty else group["Name"].iloc[0]

        records.append(
            {
                "Name": name,
                "Email": email,
                "Topic": topic,
                "Unique_Minutes": unique_minutes,
                "Total_Session_Minutes": total_session_minutes,
                "Attendance_Percentage": attendance_pct,
                "Join_Latency_Minutes": join_latency,
                "Disconnection_Count": disconnection_count,
                "Raw_Row_Count": len(group),
            }
        )

    summary = pd.DataFrame.from_records(records)
    logger.info("Built student summary with %d student-topic rows.", len(summary))
    return summary
