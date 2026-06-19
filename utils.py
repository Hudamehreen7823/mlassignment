"""
utils.py
---------
Small shared helper functions: dataframe export helpers and sample CSV
generation (used by the "Try with sample data" button in the UI).
"""

from __future__ import annotations

import io

import pandas as pd


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes for st.download_button."""
    return df.to_csv(index=False).encode("utf-8")


def to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Results") -> bytes:
    """Serialize a DataFrame to an in-memory .xlsx file's bytes."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    buffer.seek(0)
    return buffer.getvalue()


def generate_sample_csv() -> bytes:
    """
    Generate a small synthetic Zoom attendance log CSV (as bytes) that
    exercises every edge case the pipeline must handle:
      - A host row (filtered out via '(Host)' in name)
      - A staff row with an @apssdc.in email (filtered out)
      - A student with overlapping multi-device login intervals
        (mobile + laptop simultaneously)
      - A student with a disconnection/reconnection gap
      - A student joining late (positive Join_Latency_Minutes)
      - Two different Topics (sessions)
    """
    rows = [
        # --- Topic: Python Basics ---
        {"Name (original name)": "Dr. Ramesh Kumar (Host)", "Email": "ramesh.kumar@apssdc.in",
         "Topic": "Python Basics", "Join time": "2024-05-01 09:00:00", "Leave time": "2024-05-01 11:00:00"},
        {"Name (original name)": "Staff Helper", "Email": "helper@apssdc.in",
         "Topic": "Python Basics", "Join time": "2024-05-01 09:00:00", "Leave time": "2024-05-01 11:00:00"},

        # Student A: overlapping laptop + mobile sessions (multi-device)
        {"Name (original name)": "Asha Reddy", "Email": "asha.reddy@example.com",
         "Topic": "Python Basics", "Join time": "2024-05-01 09:00:00", "Leave time": "2024-05-01 10:30:00"},
        {"Name (original name)": "Asha Reddy", "Email": "asha.reddy@example.com",
         "Topic": "Python Basics", "Join time": "2024-05-01 10:00:00", "Leave time": "2024-05-01 11:00:00"},

        # Student B: disconnection and reconnection (two separate gaps)
        {"Name (original name)": "Bharath Naidu", "Email": "bharath.naidu@example.com",
         "Topic": "Python Basics", "Join time": "2024-05-01 09:05:00", "Leave time": "2024-05-01 09:45:00"},
        {"Name (original name)": "Bharath Naidu", "Email": "bharath.naidu@example.com",
         "Topic": "Python Basics", "Join time": "2024-05-01 09:55:00", "Leave time": "2024-05-01 10:50:00"},

        # Student C: joins late, leaves early (at-risk candidate)
        {"Name (original name)": "Chitra Devi", "Email": "chitra.devi@example.com",
         "Topic": "Python Basics", "Join time": "2024-05-01 10:00:00", "Leave time": "2024-05-01 10:20:00"},

        # Student D: perfect attendance
        {"Name (original name)": "Deepak Varma", "Email": "deepak.varma@example.com",
         "Topic": "Python Basics", "Join time": "2024-05-01 09:00:00", "Leave time": "2024-05-01 11:00:00"},

        # --- Topic: Data Structures ---
        {"Name (original name)": "Dr. Ramesh Kumar (Host)", "Email": "ramesh.kumar@apssdc.in",
         "Topic": "Data Structures", "Join time": "2024-05-02 09:00:00", "Leave time": "2024-05-02 10:30:00"},

        {"Name (original name)": "Asha Reddy", "Email": "asha.reddy@example.com",
         "Topic": "Data Structures", "Join time": "2024-05-02 09:00:00", "Leave time": "2024-05-02 10:30:00"},

        {"Name (original name)": "Deepak Varma", "Email": "deepak.varma@example.com",
         "Topic": "Data Structures", "Join time": "2024-05-02 09:10:00", "Leave time": "2024-05-02 10:30:00"},

        {"Name (original name)": "Chitra Devi", "Email": "chitra.devi@example.com",
         "Topic": "Data Structures", "Join time": "2024-05-02 09:45:00", "Leave time": "2024-05-02 10:00:00"},

        {"Name (original name)": "Bharath Naidu", "Email": "bharath.naidu@example.com",
         "Topic": "Data Structures", "Join time": "2024-05-02 09:00:00", "Leave time": "2024-05-02 10:30:00"},
    ]

    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")
