"""
Safety Audit Report Generator
Creates formal OSHA-compliant safety audit reports in PDF format using ReportLab
and structured CSV exports for external compliance management.
"""

import os
import datetime
from io import BytesIO
from typing import Dict, List, Any, Optional
import pandas as pd
from utils.helpers import generate_sha256_digest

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

class SafetyReportGenerator:
    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_pdf_report(
        self,
        compliance_metrics: Dict[str, Any],
        incidents: List[Dict[str, Any]],
        plant_name: str = "Industrial Facility #4 - Heavy Assembly",
        auditor_name: str = "AI Safety Surveillance Copilot"
    ) -> str:
        """
        Builds a comprehensive regulatory PDF safety audit report and writes to disk.
        Returns the path of the generated PDF file.
        """
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        verification_hash = generate_sha256_digest({
            "generated_at": timestamp_str,
            "plant_name": plant_name,
            "auditor_name": auditor_name,
            "compliance_metrics": compliance_metrics,
            "incidents": incidents,
        })
        display_hash = " ".join(verification_hash[index:index + 8] for index in range(0, len(verification_hash), 8))
        filename = f"Safety_Audit_Report_{timestamp_str}.pdf"
        file_path = os.path.join(self.output_dir, filename)

        doc = SimpleDocTemplate(
            file_path,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#0D47A1"),
            alignment=0
        )
        subtitle_style = ParagraphStyle(
            "ReportSubtitle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#546E7A"),
            leading=14
        )
        h2_style = ParagraphStyle(
            "SectionH2",
            parent=styles["Heading2"],
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#1A237E"),
            spaceBefore=10,
            spaceAfter=6
        )
        body_style = ParagraphStyle(
            "ReportBody",
            parent=styles["BodyText"],
            fontSize=9,
            leading=13,
            textColor=colors.HexColor("#263238")
        )
        table_cell_style = ParagraphStyle(
            "TableCell",
            parent=styles["Normal"],
            fontSize=8,
            leading=10
        )

        elements = []

        # Header Title
        elements.append(Paragraph("INDUSTRIAL SAFETY & COMPLIANCE AUDIT REPORT", title_style))
        elements.append(Paragraph(f"Facility: <b>{plant_name}</b> | Generated: {datetime.datetime.now().strftime('%B %d, %Y - %H:%M:%S UTC')}", subtitle_style))
        elements.append(Paragraph(f"Auditor / System: <b>{auditor_name}</b> | Standard: OSHA 29 CFR 1910 / ISO 45001", subtitle_style))
        elements.append(Spacer(1, 10))
        elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0D47A1"), spaceAfter=12))

        # KPI Summary Table
        elements.append(Paragraph("Executive Compliance Summary", h2_style))
        comp_rate = compliance_metrics.get("compliance_rate", 100.0)
        status_color = "#2E7D32" if comp_rate >= 90.0 else ("#F57F17" if comp_rate >= 75.0 else "#C62828")

        summary_data = [
            ["Metric", "Observed Value", "Regulatory Target", "Status"],
            ["Plant PPE Compliance Rate", f"{comp_rate}%", "≥ 95.0%", "COMPLIANT" if comp_rate >= 95.0 else "NON-COMPLIANT"],
            ["Total Personnel Monitored", str(compliance_metrics.get("total_persons_observed", 0)), "N/A", "LOGGED"],
            ["Recorded Safety Breaches", str(compliance_metrics.get("total_violations", 0)), "0 Target", "ATTENTION REQUIRED" if compliance_metrics.get("total_violations", 0) > 0 else "PASS"],
            ["Critical Severity Breaches", str(compliance_metrics.get("severity_breakdown", {}).get("CRITICAL", 0)), "0 Mandatory", "IMMEDIATE REVIEW" if compliance_metrics.get("severity_breakdown", {}).get("CRITICAL", 0) > 0 else "CLEAR"],
            ["Video Frames Analyzed", str(compliance_metrics.get("total_frames", 0)), "Continuous", "ACTIVE"]
        ]

        summary_table = Table(summary_data, colWidths=[160, 120, 120, 140])
        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ECEFF1")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#263238")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CFD8DC")),
            ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ]))
        elements.append(summary_table)
        elements.append(Spacer(1, 14))

        # Violation Severity Distribution Table
        elements.append(Paragraph("Violation Severity Breakdown", h2_style))
        sev = compliance_metrics.get("severity_breakdown", {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0, "NEEDS_REVIEW": 0})
        sev_data = [
            ["Severity Tier", "Count", "Recommended Regulatory Response"],
            ["CRITICAL (Imminent Life-Threatening Hazard)", str(sev.get("CRITICAL", 0)), "Immediate work stoppage & emergency interlock"],
            ["HIGH (Primary PPE Missing – High Confidence)", str(sev.get("HIGH", 0)), "Direct supervisor alert & worker reassignment"],
            ["MEDIUM (Secondary PPE Missing / Low-Conf Primary)", str(sev.get("MEDIUM", 0)), "Verbal warning & corrective equipment issuance"],
            ["LOW (Ancillary Gear Missing)", str(sev.get("LOW", 0)), "Shift-end safety log record"],
            ["NEEDS_REVIEW (Low-Confidence Detection)", str(sev.get("NEEDS_REVIEW", 0)), "Manual inspector verification required"]
        ]
        sev_table = Table(sev_data, colWidths=[180, 70, 290])
        sev_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ECEFF1")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CFD8DC")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        elements.append(sev_table)
        elements.append(Spacer(1, 14))

        # Detailed Incident Log Table
        elements.append(Paragraph("Recent Safety Breach Audit Log", h2_style))
        log_data = [["Incident ID", "Timestamp", "Zone / Location", "Violation Type", "Severity", "Worker ID"]]

        recent = incidents[-12:] if incidents else []
        if recent:
            for item in recent:
                log_data.append([
                    Paragraph(str(item.get("incident_id", "")), table_cell_style),
                    Paragraph(str(item.get("timestamp", "")), table_cell_style),
                    Paragraph(str(item.get("location_zone", "")), table_cell_style),
                    Paragraph(str(item.get("violation_type", "")), table_cell_style),
                    Paragraph(str(item.get("severity", "")), table_cell_style),
                    Paragraph(str(item.get("worker_id", "")), table_cell_style),
                ])
        else:
            log_data.append([Paragraph("No violations recorded in this operational period.", table_cell_style), "", "", "", "", ""])

        log_table = Table(log_data, colWidths=[90, 95, 120, 115, 60, 60])
        log_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ECEFF1")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CFD8DC")),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        elements.append(log_table)
        elements.append(Spacer(1, 20))

        # Signatures
        sig_data = [
            ["Certified Safety Officer Signature:", "Automated AI Copilot Verification Hash:"],
            ["_____________________________________", Paragraph(f"SHA-256:<br/>{display_hash}", table_cell_style)]
        ]
        sig_table = Table(sig_data, colWidths=[270, 270])
        sig_table.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
        ]))
        elements.append(sig_table)

        doc.build(elements)
        return file_path

    def get_pdf_bytes(
        self,
        compliance_metrics: Dict[str, Any],
        incidents: List[Dict[str, Any]],
        plant_name: str = "Industrial Facility #4 - Heavy Assembly"
    ) -> bytes:
        """Returns the PDF binary content directly for in-memory download."""
        pdf_path = self.generate_pdf_report(compliance_metrics, incidents, plant_name)
        with open(pdf_path, "rb") as f:
            data = f.read()
        return data

    def export_csv_bytes(self, incidents: List[Dict[str, Any]]) -> bytes:
        """Returns CSV bytes for incident log download."""
        df = pd.DataFrame(incidents)
        buffer = BytesIO()
        df.to_csv(buffer, index=False)
        return buffer.getvalue()
