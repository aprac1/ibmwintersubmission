"""Interactive Streamlit UI for the Student Performance Prediction Model."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import DEFAULT_DATASET_PATH, load_student_csv
from src.modeling import (
    MODE_LABELS,
    ModeArtifacts,
    load_or_train_bundle,
    predict_batch,
    predict_single_student,
    train_model_bundle,
)
from src.schema import (
    ADDRESS_OPTIONS,
    DEFAULT_STUDENT,
    EDUCATION_LEVEL_LABELS,
    FAMSIZE_OPTIONS,
    FEATURE_DESCRIPTIONS,
    GUARDIAN_OPTIONS,
    JOB_OPTIONS,
    NUMERIC_FEATURES,
    PASS_THRESHOLD,
    PERIOD_GRADE_COLUMNS,
    PSTATUS_OPTIONS,
    REASON_OPTIONS,
    SCALE_1_TO_5_LABELS,
    SCHOOL_OPTIONS,
    SEX_OPTIONS,
    STUDY_TIME_LABELS,
    TARGET_COLUMN,
    TRAVEL_TIME_LABELS,
    YES_NO_OPTIONS,
    grade_band,
)

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #0f766e 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.25rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        color: #ffffff;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
        color: #e2e8f0;
    }
    .prediction-card {
        padding: 1.25rem 1.4rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.35);
        background-color: rgba(15, 23, 42, 0.03);
        margin-bottom: 1rem;
    }
    .badge-pass {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        background-color: #dcfce7;
        color: #166534;
    }
    .badge-risk {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        background-color: #fee2e2;
        color: #991b1b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "High-Achieving": {
        **DEFAULT_STUDENT,
        "studytime": 4,
        "failures": 0,
        "absences": 2,
        "higher": "yes",
        "internet": "yes",
        "Dalc": 1,
        "Walc": 1,
        "G1": 16,
        "G2": 17,
    },
    "Average / Borderline": {
        **DEFAULT_STUDENT,
        "studytime": 2,
        "failures": 0,
        "absences": 6,
        "G1": 10,
        "G2": 10,
    },
    "At-Risk": {
        **DEFAULT_STUDENT,
        "studytime": 1,
        "failures": 2,
        "absences": 18,
        "schoolsup": "no",
        "famsup": "no",
        "higher": "no",
        "Dalc": 3,
        "Walc": 4,
        "G1": 6,
        "G2": 6,
    },
}


def _init_student_state() -> None:
    """Populate session state defaults for the prediction form."""
    for key, value in DEFAULT_STUDENT.items():
        state_key = f"student_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = value


def _apply_preset(preset_name: str) -> None:
    """Callback to load a preset student profile into widget state."""
    profile = PRESET_PROFILES[preset_name]
    for key, value in profile.items():
        st.session_state[f"student_{key}"] = value


@st.cache_data(show_spinner=False)
def _load_default_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and clean the bundled semicolon-delimited dataset."""
    return load_student_csv(DEFAULT_DATASET_PATH, require_target=True)


@st.cache_resource(show_spinner="Training student performance models...")
def _get_default_bundle(df: pd.DataFrame) -> dict[str, Any]:
    """Load cached bundle or train models for the bundled dataset."""
    return load_or_train_bundle(df)


def _render_gauge(score: float) -> go.Figure:
    """Build a Plotly gauge chart for the predicted 0-20 final grade."""
    bar_color = "#16a34a" if score >= 14 else "#2563eb" if score >= 10 else "#dc2626"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 20", "font": {"size": 34}},
            gauge={
                "axis": {"range": [0, 20], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 10], "color": "rgba(239, 68, 68, 0.16)"},
                    {"range": [10, 14], "color": "rgba(59, 130, 246, 0.14)"},
                    {"range": [14, 20], "color": "rgba(34, 197, 94, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.8,
                    "value": PASS_THRESHOLD,
                },
            },
        )
    )
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=10))
    return fig


def _collect_student_inputs(include_grades: bool) -> dict[str, Any]:
    """Render grouped student input widgets and return the current feature dict."""
    with st.expander("1. Academic History & Attendance", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            if include_grades:
                st.slider(
                    "1st Period Grade (G1)",
                    min_value=0,
                    max_value=20,
                    key="student_G1",
                    help=FEATURE_DESCRIPTIONS["G1"],
                )
                st.slider(
                    "2nd Period Grade (G2)",
                    min_value=0,
                    max_value=20,
                    key="student_G2",
                    help=FEATURE_DESCRIPTIONS["G2"],
                )
            else:
                st.info(
                    "Early-Intervention mode excludes G1 & G2 so you can assess risk "
                    "before midterm grades exist."
                )
        with c2:
            st.selectbox(
                "Weekly Study Time",
                options=list(STUDY_TIME_LABELS.keys()),
                format_func=lambda v: STUDY_TIME_LABELS[v],
                key="student_studytime",
            )
            st.number_input(
                "Past Class Failures",
                min_value=0,
                max_value=4,
                step=1,
                key="student_failures",
            )
        with c3:
            st.number_input(
                "School Absences",
                min_value=0,
                max_value=93,
                step=1,
                key="student_absences",
            )
            st.selectbox(
                "Wants Higher Education",
                options=list(YES_NO_OPTIONS.keys()),
                format_func=lambda v: YES_NO_OPTIONS[v],
                key="student_higher",
            )

    with st.expander("2. School & Support Resources", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.selectbox(
                "School",
                options=list(SCHOOL_OPTIONS.keys()),
                format_func=lambda v: SCHOOL_OPTIONS[v],
                key="student_school",
            )
            st.selectbox(
                "Reason for Choosing School",
                options=list(REASON_OPTIONS.keys()),
                format_func=lambda v: REASON_OPTIONS[v],
                key="student_reason",
            )
            st.selectbox(
                "Travel Time to School",
                options=list(TRAVEL_TIME_LABELS.keys()),
                format_func=lambda v: TRAVEL_TIME_LABELS[v],
                key="student_traveltime",
            )
        with c2:
            st.selectbox(
                "Extra School Support",
                options=list(YES_NO_OPTIONS.keys()),
                format_func=lambda v: YES_NO_OPTIONS[v],
                key="student_schoolsup",
            )
            st.selectbox(
                "Family Educational Support",
                options=list(YES_NO_OPTIONS.keys()),
                format_func=lambda v: YES_NO_OPTIONS[v],
                key="student_famsup",
            )
            st.selectbox(
                "Extra Paid Classes",
                options=list(YES_NO_OPTIONS.keys()),
                format_func=lambda v: YES_NO_OPTIONS[v],
                key="student_paid",
            )
        with c3:
            st.selectbox(
                "Extra-Curricular Activities",
                options=list(YES_NO_OPTIONS.keys()),
                format_func=lambda v: YES_NO_OPTIONS[v],
                key="student_activities",
            )
            st.selectbox(
                "Home Internet Access",
                options=list(YES_NO_OPTIONS.keys()),
                format_func=lambda v: YES_NO_OPTIONS[v],
                key="student_internet",
            )
            st.selectbox(
                "Attended Nursery School",
                options=list(YES_NO_OPTIONS.keys()),
                format_func=lambda v: YES_NO_OPTIONS[v],
                key="student_nursery",
            )

    with st.expander("3. Student Demographics, Family & Lifestyle", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.selectbox(
                "Sex",
                options=list(SEX_OPTIONS.keys()),
                format_func=lambda v: SEX_OPTIONS[v],
                key="student_sex",
            )
            st.number_input("Age", min_value=15, max_value=22, step=1, key="student_age")
            st.selectbox(
                "Home Address",
                options=list(ADDRESS_OPTIONS.keys()),
                format_func=lambda v: ADDRESS_OPTIONS[v],
                key="student_address",
            )
            st.selectbox(
                "Family Size",
                options=list(FAMSIZE_OPTIONS.keys()),
                format_func=lambda v: FAMSIZE_OPTIONS[v],
                key="student_famsize",
            )
            st.selectbox(
                "Parent Cohabitation",
                options=list(PSTATUS_OPTIONS.keys()),
                format_func=lambda v: PSTATUS_OPTIONS[v],
                key="student_Pstatus",
            )
        with c2:
            st.selectbox(
                "Primary Guardian",
                options=list(GUARDIAN_OPTIONS.keys()),
                format_func=lambda v: GUARDIAN_OPTIONS[v],
                key="student_guardian",
            )
            st.selectbox(
                "Mother's Education",
                options=list(EDUCATION_LEVEL_LABELS.keys()),
                format_func=lambda v: EDUCATION_LEVEL_LABELS[v],
                key="student_Medu",
            )
            st.selectbox(
                "Father's Education",
                options=list(EDUCATION_LEVEL_LABELS.keys()),
                format_func=lambda v: EDUCATION_LEVEL_LABELS[v],
                key="student_Fedu",
            )
            st.selectbox(
                "Mother's Job",
                options=list(JOB_OPTIONS.keys()),
                format_func=lambda v: JOB_OPTIONS[v],
                key="student_Mjob",
            )
            st.selectbox(
                "Father's Job",
                options=list(JOB_OPTIONS.keys()),
                format_func=lambda v: JOB_OPTIONS[v],
                key="student_Fjob",
            )
        with c3:
            st.selectbox(
                "In a Romantic Relationship",
                options=list(YES_NO_OPTIONS.keys()),
                format_func=lambda v: YES_NO_OPTIONS[v],
                key="student_romantic",
            )
            st.selectbox(
                "Family Relationship Quality",
                options=list(SCALE_1_TO_5_LABELS.keys()),
                format_func=lambda v: SCALE_1_TO_5_LABELS[v],
                key="student_famrel",
            )
            st.selectbox(
                "Free Time After School",
                options=list(SCALE_1_TO_5_LABELS.keys()),
                format_func=lambda v: SCALE_1_TO_5_LABELS[v],
                key="student_freetime",
            )
            st.selectbox(
                "Going Out With Friends",
                options=list(SCALE_1_TO_5_LABELS.keys()),
                format_func=lambda v: SCALE_1_TO_5_LABELS[v],
                key="student_goout",
            )
            st.selectbox(
                "Workday Alcohol Consumption",
                options=list(SCALE_1_TO_5_LABELS.keys()),
                format_func=lambda v: SCALE_1_TO_5_LABELS[v],
                key="student_Dalc",
            )
            st.selectbox(
                "Weekend Alcohol Consumption",
                options=list(SCALE_1_TO_5_LABELS.keys()),
                format_func=lambda v: SCALE_1_TO_5_LABELS[v],
                key="student_Walc",
            )
            st.selectbox(
                "Current Health Status",
                options=list(SCALE_1_TO_5_LABELS.keys()),
                format_func=lambda v: SCALE_1_TO_5_LABELS[v],
                key="student_health",
            )

    return {
        key: st.session_state[f"student_{key}"]
        for key in DEFAULT_STUDENT.keys()
    }


def _render_prediction_tab(
    artifacts: ModeArtifacts,
    selected_model: str,
    mode_key: str,
) -> None:
    """Render single-student prediction form, output gauge, and what-if analysis."""
    st.subheader("Single Student Final Grade (G3) Predictor")

    preset_cols = st.columns([1, 1, 1, 2])
    preset_cols[0].button(
        "Load High-Achieving",
        on_click=_apply_preset,
        args=("High-Achieving",),
        width="stretch",
    )
    preset_cols[1].button(
        "Load Borderline",
        on_click=_apply_preset,
        args=("Average / Borderline",),
        width="stretch",
    )
    preset_cols[2].button(
        "Load At-Risk",
        on_click=_apply_preset,
        args=("At-Risk",),
        width="stretch",
    )

    form_col, result_col = st.columns([1.65, 1.0], gap="large")

    with form_col:
        student_data = _collect_student_inputs(include_grades=(mode_key == "with_grades"))

    result = predict_single_student(artifacts, selected_model, student_data)
    pred = result["predicted_g3"]
    band_label, _ = grade_band(pred)
    status_badge = (
        '<span class="badge-pass">LIKELY TO PASS (&ge; 10.0)</span>'
        if result["will_pass"]
        else '<span class="badge-risk">AT-RISK / FAIL (&lt; 10.0)</span>'
    )

    with result_col:
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.markdown(f"**Predicted Final Grade (G3)** &nbsp; {status_badge}", unsafe_allow_html=True)
        st.plotly_chart(_render_gauge(pred), width="stretch")

        m1, m2 = st.columns(2)
        m1.metric("Performance Band", band_label.split(" (")[0])
        m2.metric(
            "Expected Range (±MAE)",
            f"{result['lower_bound']:.1f} – {result['upper_bound']:.1f}",
        )
        st.caption(
            f"Using **{selected_model}** in **{MODE_LABELS[mode_key]}** mode "
            f"(test MAE: {result['mae']:.2f} grade points)."
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("#### Quick What-If Interventions")
        scenarios: list[tuple[str, dict[str, Any]]] = [
            ("Zero absences", {**student_data, "absences": 0}),
            (
                "Increase weekly study time (+1 tier)",
                {**student_data, "studytime": min(4, int(student_data["studytime"]) + 1)},
            ),
            ("Add extra school support", {**student_data, "schoolsup": "yes"}),
        ]
        if mode_key == "with_grades":
            scenarios.append(
                (
                    "Improve G2 by +2 points",
                    {**student_data, "G2": min(20, int(student_data["G2"]) + 2)},
                )
            )

        scenario_rows = []
        for label, modified in scenarios:
            sim_pred = predict_single_student(artifacts, selected_model, modified)[
                "predicted_g3"
            ]
            delta = round(sim_pred - pred, 2)
            scenario_rows.append(
                {
                    "Scenario": label,
                    "New G3": sim_pred,
                    "Change": f"{delta:+.2f}",
                }
            )
        st.dataframe(pd.DataFrame(scenario_rows), width="stretch", hide_index=True)


def _render_model_performance_tab(
    artifacts: ModeArtifacts,
    selected_model: str,
    mode_key: str,
) -> None:
    """Render model comparison metrics, predicted-vs-actual chart, and feature drivers."""
    st.subheader(f"Model Benchmark — {MODE_LABELS[mode_key]}")
    st.caption(
        f"Evaluated on {artifacts.dataset_stats['n_samples']} students "
        f"({artifacts.dataset_stats['n_train']} train / {artifacts.dataset_stats['n_test']} hold-out test, "
        "plus 5-fold cross-validation)."
    )

    st.dataframe(artifacts.metrics, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_r2 = px.bar(
            artifacts.metrics,
            x="Model",
            y="Test R²",
            color="Model",
            text="Test R²",
            title="Test R² Score (Higher is Better)",
        )
        fig_r2.update_layout(showlegend=False, yaxis_range=[0, 1.05], height=340)
        st.plotly_chart(fig_r2, width="stretch")

    with c2:
        fig_err = px.bar(
            artifacts.metrics,
            x="Model",
            y="Test MAE",
            color="Model",
            text="Test MAE",
            title="Test Mean Absolute Error in Grade Points (Lower is Better)",
        )
        fig_err.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_err, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        preds_dict = artifacts.test_predictions[selected_model]
        scatter_df = pd.DataFrame(
            {
                "Actual G3": preds_dict["y_true"],
                "Predicted G3": preds_dict["y_pred"],
            }
        )
        scatter_df["Actual Status"] = np.where(
            scatter_df["Actual G3"] >= PASS_THRESHOLD, "Pass (>=10)", "Fail (<10)"
        )
        fig_scatter = px.scatter(
            scatter_df,
            x="Actual G3",
            y="Predicted G3",
            color="Actual Status",
            color_discrete_map={"Pass (>=10)": "#16a34a", "Fail (<10)": "#dc2626"},
            title=f"Actual vs. Predicted G3 ({selected_model})",
        )
        fig_scatter.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=20,
            y1=20,
            line=dict(color="#64748b", dash="dash"),
        )
        fig_scatter.add_hline(y=PASS_THRESHOLD, line_dash="dot", line_color="#94a3b8")
        fig_scatter.add_vline(x=PASS_THRESHOLD, line_dash="dot", line_color="#94a3b8")
        fig_scatter.update_layout(height=400, xaxis_range=[-0.5, 20.5], yaxis_range=[-0.5, 20.5])
        st.plotly_chart(fig_scatter, width="stretch")

    with c4:
        top_imp = artifacts.feature_importance.head(12).iloc[::-1]
        fig_imp = px.bar(
            top_imp,
            x="Importance",
            y="Feature",
            orientation="h",
            hover_data=["Description"],
            title=f"Top Grade Drivers (Permutation Importance — {artifacts.best_model_name})",
            color="Importance",
            color_continuous_scale="Teal",
        )
        fig_imp.update_layout(showlegend=False, coloraxis_showscale=False, height=400)
        st.plotly_chart(fig_imp, width="stretch")


def _render_explorer_tab(df: pd.DataFrame) -> None:
    """Render interactive exploratory visualizations and filterable dataset view."""
    st.subheader("Student Dataset Explorer")

    k1, k2, k3, k4 = st.columns(4)
    pass_rate = (df[TARGET_COLUMN] >= PASS_THRESHOLD).mean() * 100
    k1.metric("Total Students", f"{len(df):,}")
    k2.metric("Average Final Grade (G3)", f"{df[TARGET_COLUMN].mean():.2f} / 20")
    k3.metric("Pass Rate (G3 >= 10)", f"{pass_rate:.1f}%")
    k4.metric("Average Absences", f"{df['absences'].mean():.1f}")

    c1, c2 = st.columns(2)
    with c1:
        plot_df = df.copy()
        plot_df["Outcome"] = np.where(
            plot_df[TARGET_COLUMN] >= PASS_THRESHOLD, "Pass (>=10)", "Fail (<10)"
        )
        fig_hist = px.histogram(
            plot_df,
            x="G3",
            nbins=21,
            color="Outcome",
            color_discrete_map={"Pass (>=10)": "#16a34a", "Fail (<10)": "#dc2626"},
            title="Distribution of Final Grades (G3)",
        )
        fig_hist.add_vline(x=PASS_THRESHOLD - 0.5, line_dash="dash", line_color="#0f172a")
        fig_hist.update_layout(height=360)
        st.plotly_chart(fig_hist, width="stretch")

    with c2:
        study_df = df.copy()
        study_df["Study Time"] = study_df["studytime"].map(STUDY_TIME_LABELS)
        fig_study = px.box(
            study_df.sort_values("studytime"),
            x="Study Time",
            y="G3",
            color="Study Time",
            title="Final Grade (G3) by Weekly Study Time",
        )
        fig_study.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_study, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        fig_abs = px.scatter(
            plot_df,
            x="absences",
            y="G3",
            color="Outcome",
            size="failures",
            hover_data=["school", "age", "studytime", "G1", "G2"],
            color_discrete_map={"Pass (>=10)": "#16a34a", "Fail (<10)": "#dc2626"},
            title="Absences vs. Final Grade (bubble size = past failures)",
        )
        fig_abs.update_layout(height=360)
        st.plotly_chart(fig_abs, width="stretch")

    with c4:
        corr_cols = [c for c in ["G3", "G2", "G1", "failures", "absences", "studytime", "Medu", "Fedu", "goout", "Dalc", "Walc", "age"] if c in df.columns]
        corr_matrix = df[corr_cols].corr(numeric_only=True).round(2)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Heatmap (Numeric Features & Grades)",
        )
        fig_corr.update_layout(height=360)
        st.plotly_chart(fig_corr, width="stretch")

    st.markdown("#### Filter & Inspect Student Records")
    f1, f2, f3 = st.columns(3)
    school_filter = f1.multiselect(
        "School", options=sorted(df["school"].unique()), default=sorted(df["school"].unique())
    )
    sex_filter = f2.multiselect(
        "Sex", options=sorted(df["sex"].unique()), default=sorted(df["sex"].unique())
    )
    outcome_filter = f3.selectbox("Outcome", options=["All", "Pass (G3 >= 10)", "At-Risk (G3 < 10)"])

    filtered = df[df["school"].isin(school_filter) & df["sex"].isin(sex_filter)]
    if outcome_filter == "Pass (G3 >= 10)":
        filtered = filtered[filtered[TARGET_COLUMN] >= PASS_THRESHOLD]
    elif outcome_filter == "At-Risk (G3 < 10)":
        filtered = filtered[filtered[TARGET_COLUMN] < PASS_THRESHOLD]

    st.dataframe(filtered, width="stretch", hide_index=True)

    csv_export = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Data as Standard Comma CSV",
        data=csv_export,
        file_name="student_data_clean.csv",
        mime="text/csv",
    )


def _render_batch_tab(
    df_reference: pd.DataFrame,
    artifacts: ModeArtifacts,
    selected_model: str,
) -> None:
    """Render batch CSV upload, automatic delimiter parsing, scoring, and download."""
    st.subheader("Batch Student Grade Prediction")
    st.write(
        "Upload any student CSV file — both semicolon-separated (`;`) and "
        "comma-separated (`,`) files are detected and cleaned automatically."
    )

    sample_cols = [c for c in artifacts.feature_columns if c in df_reference.columns]
    sample_csv = df_reference[sample_cols].head(15).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Sample Input CSV (15 students)",
        data=sample_csv,
        file_name="sample_students_for_prediction.csv",
        mime="text/csv",
    )

    uploaded_batch = st.file_uploader(
        "Upload student CSV for batch predictions",
        type=["csv"],
        key="batch_uploader",
    )

    if uploaded_batch is None:
        st.info("Upload a CSV file above to generate predictions for multiple students at once.")
        return

    try:
        batch_df, batch_info = load_student_csv(uploaded_batch, require_target=False)
    except Exception as exc:
        st.error(f"Could not parse uploaded CSV: {exc}")
        return

    missing_mode_cols = [
        c for c in artifacts.feature_columns if c not in batch_df.columns
    ]
    if missing_mode_cols:
        st.error(
            "Uploaded CSV is missing columns needed for the current prediction mode: "
            + ", ".join(missing_mode_cols)
            + ". Switch to Early Intervention mode in the sidebar if your file does not include G1/G2."
        )
        return

    scored = predict_batch(artifacts, selected_model, batch_df)

    st.success(
        f"Loaded {batch_info['valid_rows']} students (detected delimiter: `{batch_info['delimiter']}`)."
    )

    c1, c2, c3 = st.columns(3)
    pass_count = int((scored["Predicted_Status"] == "Pass").sum())
    risk_count = int((scored["Predicted_Status"] == "At-Risk").sum())
    c1.metric("Students Scored", len(scored))
    c2.metric("Predicted Pass", pass_count)
    c3.metric("Predicted At-Risk", risk_count)

    st.dataframe(scored, width="stretch", hide_index=True)

    output_bytes = scored.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Scored Predictions (Comma CSV)",
        data=output_bytes,
        file_name="student_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def main() -> None:
    """Application entrypoint."""
    _init_student_state()

    st.markdown(
        """
        <div class="main-header">
            <h1>🎓 Student Performance Prediction Studio</h1>
            <p>Predict final math grades (G3 on a 0–20 scale), identify at-risk students early, and explore academic &amp; lifestyle drivers.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Configuration")
        custom_dataset = st.file_uploader(
            "Optional: Upload custom training CSV (; or ,)",
            type=["csv"],
            key="training_uploader",
            help="Leave empty to use the built-in 395-student dataset.",
        )

    if custom_dataset is not None:
        try:
            df, data_info = load_student_csv(custom_dataset, require_target=True)
            with st.spinner("Training models on your uploaded dataset..."):
                bundle = train_model_bundle(df)
            dataset_label = f"Uploaded CSV ({data_info['valid_rows']} rows)"
        except Exception as exc:
            st.error(f"Uploaded training CSV could not be used: {exc}")
            df, data_info = _load_default_dataset()
            bundle = _get_default_bundle(df)
            dataset_label = f"Built-in student-mat.csv ({data_info['valid_rows']} rows)"
    else:
        df, data_info = _load_default_dataset()
        bundle = _get_default_bundle(df)
        dataset_label = f"Built-in student-mat.csv ({data_info['valid_rows']} rows)"

    with st.sidebar:
        mode_key = st.radio(
            "Prediction Mode",
            options=list(MODE_LABELS.keys()),
            format_func=lambda k: MODE_LABELS[k],
            help="Use 'Full Context' when 1st & 2nd period grades (G1, G2) are available, or 'Early Intervention' before exams.",
        )
        artifacts: ModeArtifacts = bundle["modes"][mode_key]

        model_names = artifacts.metrics["Model"].tolist()
        best_idx = model_names.index(artifacts.best_model_name)
        selected_model = st.selectbox(
            "Prediction Model",
            options=model_names,
            index=best_idx,
            help="Ranked by lowest 5-fold cross-validation RMSE.",
        )

        sel_row = artifacts.metrics[artifacts.metrics["Model"] == selected_model].iloc[0]
        st.info(
            f"**Active Model:** {selected_model}\n\n"
            f"- Test R²: **{sel_row['Test R²']:.3f}**\n"
            f"- Test MAE: **{sel_row['Test MAE']:.2f}** pts\n"
            f"- Pass/Fail Acc: **{sel_row['Pass/Fail Acc (%)']:.1f}%**"
        )
        st.caption(
            f"Data: {dataset_label} | Delimiter: `{data_info['delimiter']}`"
        )

    tab_predict, tab_models, tab_explore, tab_batch = st.tabs(
        [
            "🎯 Predict Student Grade",
            "📊 Model Performance & Drivers",
            "🔍 Data Explorer",
            "📁 Batch CSV Prediction",
        ]
    )

    with tab_predict:
        _render_prediction_tab(artifacts, selected_model, mode_key)
    with tab_models:
        _render_model_performance_tab(artifacts, selected_model, mode_key)
    with tab_explore:
        _render_explorer_tab(df)
    with tab_batch:
        _render_batch_tab(df, artifacts, selected_model)


if __name__ == "__main__":
    main()
