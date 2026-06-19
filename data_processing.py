"""
data_processing.py
-------------------
Handles loading raw Zoom attendance CSVs, normalizing inconsistent column
names found across different Zoom export formats, and sanitizing /
filtering out instructor / staff rows.
"""

from __future__ import annotations

import logging
import re
from typing import List, Tuple

import pandas as pd

logger = logging.getLogger("data_processing")
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Column name normalization
# ---------------------------------------------------------------------------

# Maps many possible raw-header variants -> canonical internal names.
# Matching is done on a lower-cased, whitespace/punctuation-stripped key.
COLUMN_ALIASES = {
    "name": "Name",
    "nameoriginalname": "Name",
    "username": "Name",
    "participantname": "Name",
    "useremail": "Email",
    "email": "Email",
    "emailaddress": "Email",
    "jointime": "Join_Time",
    "join time": "Join_Time",
    "leavetime": "Leave_Time",
    "leave time": "Leave_Time",
    "topic": "Topic",
    "meetingtopic": "Topic",
    "sessiontopic": "Topic",
    "session": "Topic",
    "meetingid": "Meeting_ID",
    "meetingnumber": "Meeting_ID",
    "id": "Meeting_ID",
    # Meeting-level (host) metadata, present in Zoom "Meeting List Details
    # with Participants" exports. NOTE: this must be matched BEFORE the
    # generic 'durationminutes' below since pandas de-duplicates the
    # second occurrence of "Duration (minutes)" to "Duration (minutes).1"
    # -> normalized key "durationminutes1", which is intentionally left
    # unmapped (it's the per-participant duration, derivable from
    # Join_Time/Leave_Time instead).
    "starttime": "Host_Start_Time",
    "endtime": "Host_End_Time",
    "durationminutes": "Host_Duration_Minutes",
    "duration": "Host_Duration_Minutes",
}


def _normalize_key(col: str) -> str:
    """Lower-case and strip everything except letters/digits for fuzzy match."""
    return re.sub(r"[^a-z0-9]", "", col.lower())


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename raw Zoom export columns to canonical internal names:
    Name, Email, Join_Time, Leave_Time, Topic, Meeting_ID, Duration_Minutes.

    Unknown columns are left as-is. If 'Topic' is missing entirely, a
    placeholder column with a single value is created so downstream grouping
    still works for single-session exports.
    """
    rename_map = {}
    for col in df.columns:
        key = _normalize_key(col)
        if key in COLUMN_ALIASES:
            rename_map[col] = COLUMN_ALIASES[key]

    df = df.rename(columns=rename_map)

    # Ensure required columns exist
    required = ["Name", "Email", "Join_Time", "Leave_Time"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Uploaded CSV is missing required column(s): {missing}. "
            f"Detected columns: {list(df.columns)}"
        )

    if "Topic" not in df.columns:
        logger.warning(
            "No 'Topic' column detected. Treating entire file as a single "
            "session topic: 'Default Session'."
        )
        df["Topic"] = "Default Session"
    else:
        df["Topic"] = df["Topic"].fillna("Default Session")

    return df


# ---------------------------------------------------------------------------
# Sanitization / filtering
# ---------------------------------------------------------------------------

def sanitize_data(
    df: pd.DataFrame,
    extra_domains: List[str] | None = None,
    extra_name_patterns: List[str] | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Remove instructor / internal-staff rows and clean up missing values.

    - Drops rows where 'Email' ends with '@apssdc.in' (case-insensitive) or
      any of the user-supplied extra_domains.
    - Drops rows where 'Name' contains the substring '(Host)' (case-insensitive)
      or any of the user-supplied extra_name_patterns.
    - Fills missing text/categorical values gracefully so the interval-merge
      step never chokes on NaNs.

    Returns the cleaned dataframe and a list of human-readable log messages
    describing what was removed (useful for display in the UI).
    """
    logs: List[str] = []
    extra_domains = [d.strip().lower() for d in (extra_domains or []) if d.strip()]
    extra_name_patterns = [p.strip().lower() for p in (extra_name_patterns or []) if p.strip()]

    initial_rows = len(df)

    # --- Handle missing values in text/categorical columns -----------------
    for col in ["Name", "Email", "Topic"]:
        if col in df.columns:
            n_missing = df[col].isna().sum()
            if n_missing:
                logs.append(
                    f"Filled {n_missing} missing value(s) in '{col}' with placeholder."
                )
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    # --- Drop rows with missing/invalid timestamps --------------------------
    before = len(df)
    df = df.dropna(subset=["Join_Time", "Leave_Time"])
    if len(df) < before:
        logs.append(
            f"Dropped {before - len(df)} row(s) with missing Join/Leave timestamps."
        )

    # --- Filter staff/instructor emails -------------------------------------
    email_lower = df["Email"].str.lower()
    staff_domains = ["@apssdc.in"] + extra_domains
    domain_mask = pd.Series(False, index=df.index)
    for domain in staff_domains:
        domain_mask |= email_lower.str.endswith(domain)

    n_domain_drop = int(domain_mask.sum())
    if n_domain_drop:
        logs.append(
            f"Removed {n_domain_drop} row(s) belonging to staff domains: {staff_domains}."
        )
    df = df[~domain_mask]

    # --- Filter (Host) tagged names + extra name patterns --------------------
    name_lower = df["Name"].str.lower()
    name_patterns = ["(host)"] + extra_name_patterns
    name_mask = pd.Series(False, index=df.index)
    for pattern in name_patterns:
        name_mask |= name_lower.str.contains(re.escape(pattern), regex=True)

    n_name_drop = int(name_mask.sum())
    if n_name_drop:
        logs.append(
            f"Removed {n_name_drop} row(s) matching name patterns: {name_patterns}."
        )
    df = df[~name_mask]

    df = df.reset_index(drop=True)
    logs.append(
        f"Sanitization complete: {initial_rows} -> {len(df)} rows retained "
        f"({initial_rows - len(df)} removed total)."
    )
    logger.info("\n".join(logs))
    return df, logs
