"""
Regulatory PDF Report Export Module
Generates professional OSHA-compliant and ISO 45001 safety audit reports using ReportLab.
"""

import os
import datetime
from io import BytesIO
from typing import Dict, List, Any, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable
)
from config.settings import REPORTS_DIR
from utils.helpers import generate_sha256_digest

def generate_safety_audit_pdf(
    incidents: List[Dict[str, Any]],
    facility_name: str = "Industrial Bay 04 - Heavy Assembly",
    auditor_name: str = "AI Industrial Safety Copilot",
    save_to_disk: bool = True
) -> Tuple[bytes, str]:
    """
    Builds a formal safety audit report in PDF format.
    Returns (pdf_bytes, file_path_if_saved).
    """
    buffer = BytesIO()

    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    verification_hash = generate_sha256_digest({
        "generated_at": timestamp_str,
        "facility_name": facility_name,
        "auditor_name": auditor_name,
        "incidents": incidents,
    })
    display_hash = " ".join(verification_hash[index:index + 8] for index in range(0, len(verification_hash), 8))
    filename = f"OSHA_Safety_Audit_{timestamp_str}.pdf"
    disk_path = os.path.join(REPORTS_DIR, filename) if save_to_disk else ""

    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PDFTitle",
        parent=styles["Title"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0A2540"),
        alignment=0
    )
    subtitle_style = ParagraphStyle(
        "PDFSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#4A5568"),
        leading=13
    )
    h2_style = ParagraphStyle(
        "PDFHeading2",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1A365D"),
        spaceBefore=8,
        spaceAfter=4
    )
    cell_style = ParagraphStyle(
        "PDFCell",
        parent=styles["Normal"],
        fontSize=8,
        leading=10
    )

    elements = []

    # Title & Corporate Meta Header
    elements.append(Paragraph("INDUSTRIAL WORKPLACE SAFETY & PPE AUDIT REPORT", title_style))
    elements.append(Paragraph(f"Facility: <b>{facility_name}</b> | Generated: {datetime.datetime.now().strftime('%B %d, %Y - %H:%M:%S UTC')}", subtitle_style))
    elements.append(Paragraph(f"Surveillance System: <b>{auditor_name}</b> | Framework: OSHA 29 CFR 1910 / ISO 45001", subtitle_style))
    elements.append(Spacer(1, 8))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0A2540"), spaceAfter=10))

    # Executive Summary Table
    elements.append(Paragraph("1. Executive Compliance Summary", h2_style))
    total_incidents = len(incidents)
    crit_count = sum(1 for inc in incidents if inc.get("severity") == "CRITICAL")
    high_count = sum(1 for inc in incidents if inc.get("severity") == "HIGH")
    needs_review_count = sum(1 for inc in incidents if inc.get("severity") == "NEEDS_REVIEW")

    summary_data = [
        ["Audit Metric", "Observed Count", "Target Standard", "Compliance Status"],
        ["Total Recorded Incidents", str(total_incidents), "0 Target", "COMPLIANT" if total_incidents == 0 else "ATTENTION REQUIRED"],
        ["Critical Severity Violations", str(crit_count), "0 Mandatory", "CLEAR" if crit_count == 0 else "IMMEDIATE REVIEW"],
        ["High Severity Violations", str(high_count), "0 Mandatory", "CLEAR" if high_count == 0 else "CORRECTIVE ACTION"],
        ["Needs Manual Review", str(needs_review_count), "Minimise", "CLEAR" if needs_review_count == 0 else "INSPECTOR VERIFICATION"],
        ["Audit Window", "Continuous SCADA", "24/7 Monitored", "ACTIVE"]
    ]
    summary_table = Table(summary_data, colWidths=[160, 110, 120, 150])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDF2F7")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1A202C")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 12))

    # Incident Ledger Table
    elements.append(Paragraph("2. Detailed Safety Breach Ledger", h2_style))
    ledger_data = [["Incident ID", "Timestamp", "Location / Zone", "Violation Details", "Severity", "Worker"]]

    if incidents:
        for item in incidents[:15]:
            ledger_data.append([
                Paragraph(str(item.get("incident_id", "")), cell_style),
                Paragraph(str(item.get("timestamp", "")), cell_style),
                Paragraph(str(item.get("location_zone", "")), cell_style),
                Paragraph(str(item.get("violation_type", "")), cell_style),
                Paragraph(str(item.get("severity", "")), cell_style),
                Paragraph(str(item.get("worker_id", "")), cell_style)
            ])
    else:
        ledger_data.append([Paragraph("No violations recorded in this operational period.", cell_style), "", "", "", "", ""])

    ledger_table = Table(ledger_data, colWidths=[90, 95, 120, 125, 55, 55])
    ledger_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDF2F7")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    elements.append(ledger_table)
    elements.append(Spacer(1, 16))

    # Verification and Signature
    sig_data = [
        ["Plant Health & Safety Officer Signature:", "AI Surveillance Digital Verification Hash:"],
        ["__________________________________________", Paragraph(f"SHA-256:<br/>{display_hash}", cell_style)]
    ]
    sig_table = Table(sig_data, colWidths=[270, 270])
    sig_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(sig_table)

    doc.build(elements)
    pdf_bytes = buffer.getvalue()

    if save_to_disk and disk_path:
        with open(disk_path, "wb") as f:
            f.write(pdf_bytes)

    return pdf_bytes, disk_path
