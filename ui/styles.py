"""
Industrial UI Styling and CSS Themes
Provides high-visibility SCADA / Industrial Control Room aesthetics for Streamlit.
"""

INDUSTRIAL_CUSTOM_CSS = """
<style>
/* Main Container */
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 95%;
}

/* Header Banner */
.safety-header {
    background: linear-gradient(135deg, #0d1b2a 0%, #1b263b 50%, #415a77 100%);
    border-left: 6px solid #00E5FF;
    border-radius: 8px;
    padding: 18px 24px;
    margin-bottom: 20px;
    color: #ffffff;
    box-shadow: 0 4px 15px rgba(0,0,0,0.3);
}

.safety-header h1 {
    font-size: 26px;
    font-weight: 700;
    margin: 0;
    color: #FFFFFF;
    letter-spacing: 0.5px;
}

.safety-header p {
    font-size: 13px;
    margin: 4px 0 0 0;
    color: #B0BEC5;
}

/* Metric Cards */
.scada-card {
    background: #111927;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.25);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.scada-card:hover {
    border-color: #00E5FF;
    transform: translateY(-2px);
}

.scada-card .label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #94A3B8;
}

.scada-card .value {
    font-size: 24px;
    font-weight: 800;
    color: #F8FAFC;
    margin: 6px 0;
}

.scada-card .subtext {
    font-size: 11px;
    color: #64748B;
}

/* Status Badges */
.badge-safe {
    background: rgba(0, 230, 118, 0.15);
    color: #00E676;
    border: 1px solid #00E676;
    padding: 3px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
}

.badge-warning {
    background: rgba(255, 214, 0, 0.15);
    color: #FFD600;
    border: 1px solid #FFD600;
    padding: 3px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
}

.badge-danger {
    background: rgba(255, 23, 68, 0.2);
    color: #FF1744;
    border: 1px solid #FF1744;
    padding: 3px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
}

/* Live Surveillance Box */
.surveillance-container {
    border: 2px solid #334155;
    border-radius: 8px;
    overflow: hidden;
    background: #0F172A;
}

/* Chat Copilot Container */
.copilot-msg-user {
    background: #1E293B;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 8px;
    border-left: 4px solid #38BDF8;
    color: #F1F5F9;
}

.copilot-msg-agent {
    background: #0F172A;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 12px;
    border-left: 4px solid #00E5FF;
    color: #E2E8F0;
}
</style>
"""
