"""
Machinery Diagnostic Assistant
Performs rule-guided engineering root cause analysis (RCA), ISO 10816-1 vibration
severity grading, and generates actionable mitigation procedures for plant engineers.
"""

from typing import Dict, Any, List
from copilot.rag_engine import IndustrialRAGEngine

class MachineryDiagnosticAssistant:
    def __init__(self, rag_engine: IndustrialRAGEngine):
        self.rag = rag_engine

    def diagnose_sensor_readings(
        self,
        machine_name: str,
        vibration_rms: float,
        bearing_temp: float,
        discharge_pressure: float,
        acoustic_noise: float,
        motor_current: float
    ) -> Dict[str, Any]:
        """
        Evaluates physical sensor parameters against ISO 10816-1 and thermodynamic thresholds.
        """
        findings = []
        root_causes = []
        action_steps = []
        overall_severity = "NORMAL"

        # 1. Vibration Check (ISO 10816-1 Class II)
        if vibration_rms >= 7.1:
            overall_severity = "CRITICAL"
            findings.append(f"CRITICAL VIBRATION: {vibration_rms:.2f} mm/s RMS (ISO Zone D - Machine damage imminent).")
            root_causes.append("Severe unbalance, shaft bent, or catastrophic bearing race breakdown.")
            action_steps.append("Initiate immediate controlled shutdown sequence (SOP-04 LOTO).")
        elif vibration_rms >= 4.5:
            if overall_severity != "CRITICAL":
                overall_severity = "WARNING"
            findings.append(f"ELEVATED VIBRATION: {vibration_rms:.2f} mm/s RMS (ISO Zone C - Unsatisfactory for continuous run).")
            root_causes.append("Angular/parallel shaft misalignment, loose mounting base, or rolling element wear.")
            action_steps.append("Schedule laser alignment and bearing vibration spectral analysis within 48 hours.")
        elif vibration_rms >= 2.8:
            findings.append(f"Vibration acceptable: {vibration_rms:.2f} mm/s RMS (ISO Zone B).")
        else:
            findings.append(f"Vibration optimal: {vibration_rms:.2f} mm/s RMS (ISO Zone A - Good condition).")

        # 2. Thermal Check
        if bearing_temp >= 90.0:
            overall_severity = "CRITICAL"
            findings.append(f"THERMAL RUNAWAY: Bearing temp {bearing_temp:.1f}°C exceeds critical threshold (90°C).")
            root_causes.append("Severe lubrication failure, high friction contact, or blocked cooling passage.")
            action_steps.append("Inspect lubricant level immediately; check cooling water flow.")
        elif bearing_temp >= 75.0:
            if overall_severity == "NORMAL":
                overall_severity = "WARNING"
            findings.append(f"ELEVATED TEMPERATURE: Bearing temp {bearing_temp:.1f}°C is in warning range (75-90°C).")
            root_causes.append("Viscosity degradation, grease over-packing, or elevated ambient thermal load.")
            action_steps.append("Sample oil for thermal oxidation and verify heat dissipation airflow.")

        # 3. Pressure & Cavitation Check
        if discharge_pressure < 4.0 and vibration_rms > 3.5:
            findings.append(f"POSSIBLE CAVITATION: Low pressure ({discharge_pressure:.2f} bar) coupled with elevated vibration.")
            root_causes.append("Pump suction starvation, vapor bubble collapse, or clogged suction strainer.")
            action_steps.append("Verify suction line valve opening and clean suction strainer basket.")

        # 4. Acoustic Check
        if acoustic_noise >= 92.0:
            findings.append(f"EXCESSIVE ACOUSTIC NOISE: {acoustic_noise:.1f} dBA requires mandatory double hearing protection (OSHA 1910.95).")
            action_steps.append("Enforce PPE hearing protection zone around equipment.")

        # If everything is within limits
        if not root_causes:
            root_causes.append("No abnormal mechanical failure modes detected; machine operates within design envelope.")
            action_steps.append("Continue standard routine monitoring and scheduled lubrication cycles.")

        # Query RAG engine for relevant SOP
        search_query = f"{machine_name} vibration {vibration_rms} temperature {bearing_temp}"
        rag_results = self.rag.search(search_query, top_k=2)

        return {
            "machine_name": machine_name,
            "overall_severity": overall_severity,
            "findings": findings,
            "probable_root_causes": root_causes,
            "recommended_actions": action_steps,
            "rag_references": [
                {"title": r["header"], "doc": r["source_file"], "score": r["similarity_score"]}
                for r in rag_results
            ]
        }
