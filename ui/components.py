"""
SCADA & Industrial Streamlit UI Components
Reusable Plotly visualizations, telemetry gauges, ISO 10816 charts, and KPI cards.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

def create_gauge_chart(
    value: float,
    title: str,
    unit: str,
    min_val: float = 0.0,
    max_val: float = 12.0,
    warning_val: float = 4.5,
    critical_val: float = 7.1
) -> go.Figure:
    """
    Renders an industrial radial dial gauge chart with ISO threshold color bands.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': f"<b>{title}</b><br><span style='font-size:12px;color:#94A3B8;'>{unit}</span>", 'font': {'size': 14, 'color': '#E2E8F0'}},
        number={'suffix': f" {unit}", 'font': {'size': 22, 'color': '#F8FAFC'}},
        gauge={
            'axis': {'range': [min_val, max_val], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': "#38BDF8", 'thickness': 0.25},
            'bgcolor': "#0F172A",
            'borderwidth': 1,
            'bordercolor': "#334155",
            'steps': [
                {'range': [min_val, warning_val], 'color': "rgba(0, 230, 118, 0.25)"},
                {'range': [warning_val, critical_val], 'color': "rgba(255, 214, 0, 0.3)"},
                {'range': [critical_val, max_val], 'color': "rgba(255, 23, 68, 0.35)"}
            ],
            'threshold': {
                'line': {'color': "#FF1744", 'width': 3},
                'thickness': 0.75,
                'value': critical_val
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=35, b=20),
        height=220
    )
    return fig

def create_telemetry_trend_chart(df: pd.DataFrame, machine_id: str) -> go.Figure:
    """
    Plots multi-sensor historical degradation trends over operational hours.
    """
    m_df = df[df["machine_id"] == machine_id].sort_values("operating_hours")
    if m_df.empty:
        m_df = df.sort_values("operating_hours")

    fig = go.Figure()

    # Vibration trace
    fig.add_trace(go.Scatter(
        x=m_df["operating_hours"],
        y=m_df["vibration_rms"],
        name="Vibration (mm/s RMS)",
        line=dict(color="#00E5FF", width=2.5),
        mode="lines"
    ))

    # Bearing Temperature trace (secondary y-axis)
    fig.add_trace(go.Scatter(
        x=m_df["operating_hours"],
        y=m_df["bearing_temp"],
        name="Bearing Temp (°C)",
        line=dict(color="#FF9100", width=2, dash="dot"),
        yaxis="y2",
        mode="lines"
    ))

    # ISO Warning threshold line
    fig.add_hline(
        y=4.5,
        line_dash="dash",
        line_color="#FFD600",
        annotation_text="ISO 10816 Zone C (Warning)",
        annotation_position="top left"
    )
    fig.add_hline(
        y=7.1,
        line_dash="dash",
        line_color="#FF1744",
        annotation_text="ISO 10816 Zone D (Critical)",
        annotation_position="bottom left"
    )

    fig.update_layout(
        title=f"<b>Sensor Telemetry Degradation Trend - {machine_id}</b>",
        title_font=dict(color="#F8FAFC", size=15),
        paper_bgcolor="#0F172A",
        plot_bgcolor="#111927",
        font=dict(color="#94A3B8"),
        xaxis=dict(title="Operating Cumulative Hours / Cycles", gridcolor="#1E293B", zeroline=False),
        yaxis=dict(title="Vibration RMS (mm/s)", gridcolor="#1E293B", zeroline=False),
        yaxis2=dict(
            title="Bearing Temp (°C)",
            overlaying="y",
            side="right",
            gridcolor="#1E293B",
            zeroline=False
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=50, b=40),
        height=360
    )
    return fig

def create_feature_importance_chart(importances: Dict[str, float]) -> go.Figure:
    """
    Renders bar chart of real feature importances from the trained RUL model.
    """
    df = pd.DataFrame(list(importances.items()), columns=["Feature", "Importance"])
    df = df.sort_values("Importance", ascending=True)

    fig = px.bar(
        df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="<b>RUL Random Forest Model Feature Importance</b>",
        color="Importance",
        color_continuous_scale="Viridis"
    )
    fig.update_layout(
        paper_bgcolor="#0F172A",
        plot_bgcolor="#111927",
        font=dict(color="#94A3B8"),
        title_font=dict(color="#F8FAFC", size=14),
        xaxis=dict(gridcolor="#1E293B"),
        yaxis=dict(gridcolor="#1E293B"),
        margin=dict(l=30, r=20, t=40, b=30),
        height=260,
        coloraxis_showscale=False
    )
    return fig

def create_compliance_donut_chart(severity_breakdown: Dict[str, int]) -> go.Figure:
    """
    Renders donut chart of safety violations by severity category.
    """
    labels = list(severity_breakdown.keys())
    values = list(severity_breakdown.values())

    colors_dict = {
        "LOW": "#4CAF50",
        "MEDIUM": "#FFB300",
        "HIGH": "#FB8C00",
        "CRITICAL": "#E53935",
        "NEEDS_REVIEW": "#78909C"
    }
    chart_colors = [colors_dict.get(l, "#90A4AE") for l in labels]

    if sum(values) == 0:
        labels = ["100% Compliant"]
        values = [1]
        chart_colors = ["#00E676"]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=chart_colors)
    )])
    fig.update_layout(
        title="<b>Safety Incident Severity Distribution</b>",
        title_font=dict(color="#F8FAFC", size=14),
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        font=dict(color="#94A3B8"),
        margin=dict(l=20, r=20, t=40, b=20),
        height=260,
        legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
    )
    return fig

def create_health_radar_chart(telemetry: Dict[str, float]) -> go.Figure:
    """
    Creates a spider / radar chart showing multi-variable operational parameters.
    """
    # Normalize indicators to 0-100% scale
    vib_score = max(0, min(100, 100 - (telemetry.get("vibration_rms", 1.5) / 7.1) * 100))
    temp_score = max(0, min(100, 100 - max(0, (telemetry.get("bearing_temp", 45.0) - 40) / 50 * 100)))
    press_score = max(0, min(100, (telemetry.get("discharge_pressure", 5.0) / 5.5) * 100))
    acoustic_score = max(0, min(100, 100 - max(0, (telemetry.get("acoustic_noise", 70.0) - 60) / 35 * 100)))
    current_score = max(0, min(100, 100 - max(0, (telemetry.get("motor_current", 15.0) - 10) / 20 * 100)))

    categories = ["Vibration Dynamics", "Thermal Stability", "Discharge Pressure", "Acoustic Noise", "Motor Current Load"]
    values = [vib_score, temp_score, press_score, acoustic_score, current_score]
    values.append(values[0])  # Close radar
    categories.append(categories[0])

    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=values,
                theta=categories,
                fill="toself",
                fillcolor="rgba(0, 229, 255, 0.2)",
                line=dict(color="#00E5FF", width=2),
                name="Asset Health Metric"
            )
        ]
    )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#1E293B", linecolor="#334155"),
            angularaxis=dict(gridcolor="#1E293B", linecolor="#334155")
        ),
        paper_bgcolor="#0F172A",
        font=dict(color="#94A3B8"),
        title="<b>Machinery Health Multi-Axis Radar</b>",
        title_font=dict(color="#F8FAFC", size=14),
        margin=dict(l=35, r=35, t=40, b=30),
        height=260
    )
    return fig
