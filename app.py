"""
app.py
-------
Student Certification Eligibility & Engagement Analytics Platform
====================================================================

A local Streamlit dashboard that:
  1. Ingests a raw Zoom attendance-log CSV.
  2. Sanitizes it (drops staff/instructor rows, handles missing data).
  3. Runs an interval-merging engine to compute TRUE unique attendance
     minutes per student per topic (handles multi-device overlaps and
     disconnect/reconnect gaps correctly).
  4. Applies a dynamic certification-eligibility threshold.
  5. Runs K-Means clustering to assign Engagement Profiles
     (High Engagement / Passive-Unstable / At-Risk) and flags students
     for automated follow-up.
  6. Presents an interactive analytics dashboard + searchable/filterable
     student directory with CSV/Excel export.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import logging

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.attendance_engine import build_student_summary
from modules.data_processing import normalize_columns, sanitize_data
from modules.ml_engine import run_clustering
from modules.utils import generate_sample_csv, to_csv_bytes, to_excel_bytes

# ---------------------------------------------------------------------------
# Page / logging configuration
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("app")

st.set_page_config(
    page_title="Student Certification & Engagement Analytics",
    page_icon="🎓",
    layout="wide",
)

PROFILE_COLORS = {
    "High Engagement": "#22c55e",
    "Passive/Unstable": "#f59e0b",
    "At-Risk": "#ef4444",
}


# ---------------------------------------------------------------------------
# Cached processing pipeline
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    import io
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def process_pipeline(
    file_bytes: bytes,
    extra_domains: tuple[str, ...],
    extra_name_patterns: tuple[str, ...],
):
    """
    Full deterministic pipeline (cached on raw bytes + filter config):
    load -> normalize columns -> sanitize -> interval-merge summary.
    Returns (summary_df, sanitize_logs).
    """
    raw_df = load_csv(file_bytes)
    norm_df = normalize_columns(raw_df)
    clean_df, logs = sanitize_data(
        norm_df, extra_domains=list(extra_domains), extra_name_patterns=list(extra_name_patterns)
    )
    summary = build_student_summary(clean_df)
    return summary, logs, len(raw_df)


# ---------------------------------------------------------------------------
# Sidebar — Upload & Configuration
# ---------------------------------------------------------------------------

st.sidebar.title("⚙️ Upload & Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Drag & drop Zoom attendance CSV here", type=["csv"], accept_multiple_files=False
)

use_sample = st.sidebar.button("📄 Load sample dataset", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Eligibility & Clustering")

threshold = st.sidebar.slider(
    "Certification Threshold (%)", min_value=0.0, max_value=100.0, value=60.0, step=0.5
)
n_clusters = st.sidebar.slider(
    "K-Means Cluster Count", min_value=2, max_value=6, value=3, step=1
)

st.sidebar.markdown("---")
st.sidebar.subheader("Additional Staff Filters")

extra_domains_raw = st.sidebar.text_input(
    "Extra staff email domains (comma-separated)",
    placeholder="e.g. @nasscom.in, @govt-trainer.org",
)
extra_names_raw = st.sidebar.text_input(
    "Extra name patterns to exclude (comma-separated)",
    placeholder="e.g. (Co-Host), (TA)",
)

extra_domains = tuple(d.strip() for d in extra_domains_raw.split(",") if d.strip())
extra_names = tuple(p.strip() for p in extra_names_raw.split(",") if p.strip())


# ---------------------------------------------------------------------------
# Resolve the active data source
# ---------------------------------------------------------------------------

file_bytes = None
source_label = None

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    source_label = uploaded_file.name
elif use_sample or st.session_state.get("use_sample_persist"):
    st.session_state["use_sample_persist"] = True
    file_bytes = generate_sample_csv()
    source_label = "sample_zoom_log.csv (generated)"


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

st.title("🎓 Student Certification Eligibility & Engagement Analytics")
st.caption(
    "Upload a raw Zoom attendance log to compute true unique attendance, "
    "apply dynamic certification eligibility rules, and surface ML-driven "
    "engagement profiles for follow-up."
)

if file_bytes is None:
    st.info(
        "👈 Upload a Zoom attendance CSV from the sidebar, or click "
        "**'Load sample dataset'** to explore the platform with synthetic data."
    )
    with st.expander("Expected CSV columns"):
        st.markdown(
            """
            The app auto-detects common Zoom export header variants, but at minimum
            your CSV should contain:

            - **Name** (e.g. `Name (original name)`)
            - **Email** (e.g. `User Email` / `Email`)
            - **Join time** / **Leave time**
            - **Topic** *(optional — if absent, the whole file is treated as one session)*
            """
        )
    st.stop()

# --- Run pipeline -----------------------------------------------------------
try:
    with st.spinner("Processing attendance log..."):
        summary, sanitize_logs, raw_row_count = process_pipeline(
            file_bytes, extra_domains, extra_names
        )
except ValueError as e:
    st.error(f"❌ {e}")
    st.stop()

if summary.empty:
    st.warning(
        "No student rows remained after sanitization. Check your filters "
        "or verify the CSV has student data beyond staff/host rows."
    )
    with st.expander("Sanitization log"):
        for line in sanitize_logs:
            st.write("•", line)
    st.stop()

# --- Apply eligibility threshold (recomputed live on slider change) ---------
summary["Eligible"] = summary["Attendance_Percentage"].apply(
    lambda p: "Yes" if p >= threshold else "No"
)

# --- Run clustering / engagement profiling -----------------------------------
results = run_clustering(summary, n_clusters=n_clusters)

with st.expander(f"📋 Processing log — {source_label}"):
    st.write(f"Raw rows ingested: **{raw_row_count}**")
    for line in sanitize_logs:
        st.write("•", line)
    st.write(
        f"Final student-topic rows after interval merging: **{len(results)}**"
    )


# ---------------------------------------------------------------------------
# Tabs: Analytics Dashboard | Student Directory
# ---------------------------------------------------------------------------

tab_dashboard, tab_directory = st.tabs(["📊 Analytics Dashboard", "📋 Student Directory & Export"])

# =============================================================================
# TAB 1 — Analytics Dashboard
# =============================================================================
with tab_dashboard:
    total_records = len(results)
    unique_students = results["Email"].nunique()
    eligible_rate = (results["Eligible"] == "Yes").mean() * 100
    avg_attendance_minutes = results["Unique_Minutes"].mean()
    avg_attendance_pct = results["Attendance_Percentage"].mean()

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Student-Topic Records", f"{total_records}")
    col2.metric("Unique Students", f"{unique_students}")
    col3.metric("Overall Eligibility Rate", f"{eligible_rate:.1f}%")
    col4.metric("Avg. Attended Minutes", f"{avg_attendance_minutes:.1f}")
    col5.metric("Avg. Attendance %", f"{avg_attendance_pct:.1f}%")

    st.markdown("---")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Eligible vs Ineligible by Topic")
        topic_elig = (
            results.groupby(["Topic", "Eligible"]).size().reset_index(name="Count")
        )
        fig_bar = px.bar(
            topic_elig,
            x="Topic",
            y="Count",
            color="Eligible",
            barmode="group",
            color_discrete_map={"Yes": "#22c55e", "No": "#ef4444"},
            text="Count",
        )
        fig_bar.update_layout(legend_title_text="Eligible")
        st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        st.subheader("Overall Eligibility Split")
        overall_counts = results["Eligible"].value_counts().reset_index()
        overall_counts.columns = ["Eligible", "Count"]
        fig_pie = px.pie(
            overall_counts,
            names="Eligible",
            values="Count",
            color="Eligible",
            color_discrete_map={"Yes": "#22c55e", "No": "#ef4444"},
            hole=0.45,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")
    st.subheader("Engagement Profiles (K-Means Clustering)")

    eng_col1, eng_col2 = st.columns([2, 1])

    with eng_col1:
        fig_scatter = px.scatter(
            results,
            x="Join_Latency_Minutes",
            y="Attendance_Percentage",
            color="Engagement_Profile",
            size="Disconnection_Count",
            size_max=22,
            hover_data=["Name", "Email", "Topic", "Unique_Minutes"],
            color_discrete_map=PROFILE_COLORS,
            title="Attendance % vs Join Latency (bubble size = disconnections)",
        )
        fig_scatter.add_hline(
            y=threshold, line_dash="dash", line_color="gray",
            annotation_text=f"Eligibility threshold ({threshold:.1f}%)",
            annotation_position="bottom right",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with eng_col2:
        profile_counts = results["Engagement_Profile"].value_counts().reset_index()
        profile_counts.columns = ["Engagement_Profile", "Count"]
        fig_profile_bar = px.bar(
            profile_counts,
            x="Engagement_Profile",
            y="Count",
            color="Engagement_Profile",
            color_discrete_map=PROFILE_COLORS,
            text="Count",
            title="Profile Distribution",
        )
        fig_profile_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_profile_bar, use_container_width=True)

        followup_count = int(results["Needs_Followup"].sum())
        st.metric("🚩 Flagged for Follow-up", followup_count)

# =============================================================================
# TAB 2 — Student Directory & Export
# =============================================================================
with tab_directory:
    st.subheader("Student Directory")

    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)

    with filter_col1:
        topic_options = ["All"] + sorted(results["Topic"].unique().tolist())
        topic_filter = st.selectbox("Filter by Topic", topic_options)

    with filter_col2:
        eligibility_filter = st.selectbox("Filter by Eligibility", ["All", "Yes", "No"])

    with filter_col3:
        profile_options = ["All"] + sorted(results["Engagement_Profile"].unique().tolist())
        profile_filter = st.selectbox("Filter by Engagement Profile", profile_options)

    with filter_col4:
        search_query = st.text_input("Search name / email", placeholder="Type to search...")

    filtered = results.copy()
    if topic_filter != "All":
        filtered = filtered[filtered["Topic"] == topic_filter]
    if eligibility_filter != "All":
        filtered = filtered[filtered["Eligible"] == eligibility_filter]
    if profile_filter != "All":
        filtered = filtered[filtered["Engagement_Profile"] == profile_filter]
    if search_query:
        q = search_query.lower()
        filtered = filtered[
            filtered["Name"].str.lower().str.contains(q)
            | filtered["Email"].str.lower().str.contains(q)
        ]

    display_columns = [
        "Name", "Email", "Topic", "Unique_Minutes", "Total_Session_Minutes",
        "Attendance_Percentage", "Join_Latency_Minutes", "Disconnection_Count",
        "Engagement_Profile", "Eligible", "Needs_Followup",
    ]
    display_df = filtered[display_columns].rename(columns={
        "Unique_Minutes": "True Attended Minutes",
        "Total_Session_Minutes": "Host Session Minutes",
        "Attendance_Percentage": "Attendance %",
        "Join_Latency_Minutes": "Join Latency (min)",
        "Disconnection_Count": "Disconnections",
        "Engagement_Profile": "Engagement Profile",
        "Eligible": "Certification Eligible",
        "Needs_Followup": "Needs Follow-up",
    })

    st.dataframe(
        display_df.sort_values(["Topic", "Attendance %"], ascending=[True, False]),
        use_container_width=True,
        height=420,
        column_config={
            "Attendance %": st.column_config.ProgressColumn(
                "Attendance %", min_value=0, max_value=100, format="%.2f%%"
            ),
        },
    )

    st.caption(f"Showing {len(display_df)} of {len(results)} student-topic records.")

    st.markdown("---")
    st.subheader("Export Results")
    export_col1, export_col2 = st.columns(2)

    with export_col1:
        st.download_button(
            "⬇️ Download filtered results (CSV)",
            data=to_csv_bytes(display_df),
            file_name="certification_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with export_col2:
        st.download_button(
            "⬇️ Download filtered results (Excel)",
            data=to_excel_bytes(display_df, sheet_name="Certification Results"),
            file_name="certification_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
