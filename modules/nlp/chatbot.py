"""
Refined Industrial Safety & Maintenance RAG Chatbot
Robust, unbiased conversational assistant over SQLite incident records and OSHA/ISO standards.
Features flexible multi-intent query understanding, semantic vector search,
and strict anti-hallucination grounding with explicit data absence reporting.
"""

import re
import datetime
from typing import Dict, Any, List, Optional, Tuple
from modules.database.db_manager import DatabaseManager
from modules.nlp.embeddings import DenseVectorIndex
from copilot.rag_engine import IndustrialRAGEngine

class IndustrialSafetyChatbot:
    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        rag_engine: Optional[IndustrialRAGEngine] = None
    ):
        self.db = db_manager or DatabaseManager()
        self.rag = rag_engine or IndustrialRAGEngine()
        self.vector_index = DenseVectorIndex()
        self._refresh_incident_index()

    def _refresh_incident_index(self):
        """Indexes all active SQLite incidents into vector index for semantic retrieval."""
        all_incidents = self.db.get_all_incidents()
        if all_incidents:
            docs = []
            for inc in all_incidents:
                text = (
                    f"Incident {inc['incident_id']} on {inc['timestamp']}: category {inc['category']}, "
                    f"severity {inc['severity']}, violation: {inc['violation_type']}. "
                    f"Worker {inc['worker_id']} in {inc['location_zone']}. "
                    f"Description: {inc['description']} "
                    f"Action: {inc['preventive_action']} Status: {inc['status']}"
                )
                docs.append({
                    "id": inc["incident_id"],
                    "text": text,
                    "metadata": inc
                })
            self.vector_index.build_index(docs)

    def _get_regulatory_context(self, topic: str) -> Tuple[str, List[str]]:
        """Fetches relevant OSHA/ISO regulatory standards snippet and citations."""
        try:
            rag_res = self.rag.query_copilot(topic)
            if rag_res and rag_res.get("confidence", 0) >= 0.10 and rag_res.get("answer"):
                ans = rag_res["answer"]
                if len(ans) > 450:
                    ans = ans[:450].rsplit(" ", 1)[0] + "..."
                cites = rag_res.get("citations", [])
                reg_text = f"\n\n---\n### 📖 Regulatory Compliance Standard (OSHA / ISO)\n{ans}"
                return reg_text, cites
        except Exception:
            pass
        return "", []

    def answer_query(self, query: str) -> Dict[str, Any]:
        """
        Interprets natural language queries, performs structured SQL queries on SQLite,
        and falls back to semantic vector search and OSHA standards.
        Enriched with Hybrid RAG: structured SQLite facts combined with regulatory standards.
        """
        self._refresh_incident_index()
        q_clean = query.strip()
        q_lower = q_clean.lower()
        today_str = datetime.datetime.now().strftime("%Y-%m-%d")

        # 1. Total count or general summary of violations
        if any(w in q_lower for w in ["total incident", "total violation", "how many violation", "how many incident", "summary of incident"]):
            if "today" in q_lower:
                records = [i for i in self.db.get_all_incidents() if i["timestamp"].startswith(today_str)]
                time_ctx = f"today ({today_str})"
            else:
                records = self.db.get_all_incidents()
                time_ctx = "in total"

            count = len(records)
            if count == 0:
                answer = f"According to verified SQLite records, there are **0 safety incidents recorded** {time_ctx}."
            else:
                crit_count = sum(1 for i in records if i["severity"] == "CRITICAL")
                high_count = sum(1 for i in records if i["severity"] == "HIGH")
                answer = (
                    f"There are **{count} safety incident(s)** recorded {time_ctx}:\n"
                    f"- 🔴 Critical: {crit_count}\n"
                    f"- 🟠 High: {high_count}\n"
                    f"- 🟡 Medium/Low: {count - crit_count - high_count}\n\n"
                    f"**Recent Highlights:**\n"
                )
                for r in records[:5]:
                    answer += f"- **{r['incident_id']}** ({r['severity']}): {r['violation_type']} [{r['location_zone']}]\n"

            reg_text, reg_cites = self._get_regulatory_context("PPE violation industrial workplace safety standards")
            return {
                "answer": answer + reg_text,
                "source": "SQLite Incident Database & OSHA Standards",
                "citations": [f"SQLite Table: `incidents` (Filter: {time_ctx})"] + reg_cites[:2],
                "records_found": count
            }

        # 2. Helmet / Hardhat Violations
        elif any(w in q_lower for w in ["helmet", "hardhat", "head protection"]):
            incidents = self.db.filter_incidents(search_query="helmet")
            if "today" in q_lower:
                incidents = [inc for inc in incidents if inc["timestamp"].startswith(today_str)]
                time_ctx = f"today ({today_str})"
            else:
                time_ctx = "in the database"

            count = len(incidents)
            if count == 0:
                answer = f"Verified SQLite records confirm **0 helmet violations** {time_ctx}."
            else:
                answer = f"Found **{count} helmet violation record(s)** {time_ctx}:\n"
                for inc in incidents:
                    answer += f"- **{inc['incident_id']}** ({inc['severity']}): {inc['violation_type']} at {inc['location_zone']} (Worker: {inc['worker_id']})\n"

            reg_text, reg_cites = self._get_regulatory_context("head protection helmet hardhat OSHA 1910.135")
            return {
                "answer": answer + reg_text,
                "source": "SQLite Incident Database & OSHA 1910.135",
                "citations": [f"SQLite Search: 'helmet' ({count} matches)"] + reg_cites[:2],
                "records_found": count
            }

        # 3. High-Visibility Safety Vest Violations
        elif any(w in q_lower for w in ["vest", "high-vis", "high visibility", "reflective vest"]):
            vest_incidents = self.db.filter_incidents(search_query="vest")
            count = len(vest_incidents)
            if count == 0:
                answer = "No incidents involving missing safety vests were found in the database records."
            else:
                answer = f"Found **{count} incident(s)** involving missing safety vests:\n\n"
                for inc in vest_incidents:
                    answer += f"- **{inc['incident_id']}** [{inc['timestamp']}]: {inc['violation_type']} in {inc['location_zone']} (Severity: {inc['severity']})\n"

            reg_text, reg_cites = self._get_regulatory_context("high visibility vest ANSI ISEA 107 safety apparel")
            return {
                "answer": answer + reg_text,
                "source": "SQLite Incident Database & ANSI/ISEA Standards",
                "citations": [f"SQLite Search: 'vest' ({count} matches)"] + reg_cites[:2],
                "records_found": count
            }

        # 4. Highest Severity / Critical Incidents
        elif any(w in q_lower for w in ["highest severity", "most severe", "critical incident", "critical breach", "critical violation"]):
            criticals = self.db.filter_incidents(severity="CRITICAL")
            if not criticals:
                criticals = self.db.filter_incidents(severity="HIGH")

            if not criticals:
                return {
                    "answer": "No CRITICAL or HIGH severity incidents currently exist in the database. All records are currently within satisfactory or low-risk limits.",
                    "source": "SQLite Incident Database",
                    "citations": ["SQLite query: severity IN ('CRITICAL', 'HIGH')"],
                    "records_found": 0
                }

            top = criticals[0]
            answer = (
                f"The highest severity incident on record is **{top['incident_id']}** (Severity: **{top['severity']}**).\n\n"
                f"- **Timestamp:** {top['timestamp']}\n"
                f"- **Violation:** {top['violation_type']}\n"
                f"- **Location:** {top['location_zone']}\n"
                f"- **Worker Entity:** {top['worker_id']}\n"
                f"- **Confidence:** {top['confidence']*100:.1f}%\n"
                f"- **Corrective Action (CAPA):** {top['preventive_action']}"
            )
            reg_text, reg_cites = self._get_regulatory_context(f"critical incident emergency response {top['violation_type']}")
            return {
                "answer": answer + reg_text,
                "source": "SQLite Incident Database & OSHA Emergency Protocols",
                "citations": [f"Incident Record: {top['incident_id']}"] + reg_cites[:2],
                "records_found": len(criticals)
            }

        # 5. Last 7 Days / Weekly Summary
        elif any(w in q_lower for w in ["last seven days", "last 7 days", "past week", "weekly summary", "this week"]):
            seven_days_ago = (datetime.datetime.now() - datetime.timedelta(days=7)).strftime("%Y-%m-%d")
            recent = self.db.filter_incidents(start_date=seven_days_ago)

            if not recent:
                return {
                    "answer": f"No incidents have been logged in the past 7 days (since {seven_days_ago}). All zones compliant.",
                    "source": "SQLite Incident Database",
                    "citations": [f"Date window >= {seven_days_ago}"],
                    "records_found": 0
                }

            crit_count = sum(1 for i in recent if i["severity"] == "CRITICAL")
            high_count = sum(1 for i in recent if i["severity"] == "HIGH")
            answer = (
                f"### Incident Summary (Last 7 Days - Since {seven_days_ago})\n"
                f"- **Total Recorded Events:** {len(recent)}\n"
                f"- **Critical Severity:** {crit_count}\n"
                f"- **High Severity:** {high_count}\n\n"
                f"**Latest Events:**\n"
            )
            for inc in recent[:6]:
                answer += f"- `{inc['timestamp']}`: **{inc['incident_id']}** ({inc['severity']}) — {inc['violation_type']} [{inc['location_zone']}]\n"

            return {
                "answer": answer,
                "source": "SQLite Incident Database",
                "citations": [f"Records from {seven_days_ago} to present ({len(recent)} entries)"],
                "records_found": len(recent)
            }

        # 6. Specific Worker Query (e.g. "worker 1", "WORKER-02")
        worker_match = re.search(r"worker[- ]?(\d+)", q_lower)
        if worker_match:
            w_num = int(worker_match.group(1))
            w_id = f"WORKER-{w_num:02d}"
            w_incidents = [i for i in self.db.get_all_incidents() if i["worker_id"].upper() == w_id]

            if not w_incidents:
                return {
                    "answer": f"No recorded safety infractions on file for entity **{w_id}**.",
                    "source": "SQLite Incident Database",
                    "citations": [f"Worker ID: {w_id}"],
                    "records_found": 0
                }

            answer = f"Found **{len(w_incidents)} incident(s)** involving **{w_id}**:\n"
            for inc in w_incidents:
                answer += f"- **{inc['incident_id']}** [{inc['timestamp']}]: {inc['violation_type']} ({inc['severity']}) in {inc['location_zone']}\n"

            return {
                "answer": answer,
                "source": "SQLite Incident Database",
                "citations": [f"Worker Record: {w_id}"],
                "records_found": len(w_incidents)
            }

        # 7. Semantic Vector Search over Stored Incident Database
        matched_docs = self.vector_index.search(query, top_k=2, threshold=0.18)
        if matched_docs:
            top_doc = matched_docs[0]
            meta = top_doc.get("metadata", {})
            answer = (
                f"I located a relevant incident in the database:\n\n"
                f"**{meta.get('incident_id', 'Incident')}** (Severity: **{meta.get('severity', 'N/A')}**)\n"
                f"- **Date/Time:** {meta.get('timestamp')}\n"
                f"- **Violation:** {meta.get('violation_type')}\n"
                f"- **Location:** {meta.get('location_zone')}\n"
                f"- **Description:** {meta.get('description')}\n"
                f"- **Action (CAPA):** {meta.get('preventive_action')}\n\n"
                f"*(Dense Vector Similarity Score: {top_doc['similarity_score']*100:.1f}%)*"
            )
            return {
                "answer": answer,
                "source": "SQLite Incident Vector Index",
                "citations": [f"Incident {meta.get('incident_id')}"],
                "records_found": len(matched_docs)
            }

        # 8. Regulatory Standards Search (OSHA 1910 / ISO 10816)
        rag_res = self.rag.query_copilot(query)
        if rag_res["confidence"] >= 0.22:
            return {
                "answer": rag_res["answer"],
                "source": "Regulatory Knowledge Base (OSHA / ISO Standards)",
                "citations": rag_res["citations"],
                "records_found": 1
            }

        # 9. Explicit Absence of Information (Strictly Zero Hallucination)
        return {
            "answer": (
                "I searched the active SQLite incident database and verified OSHA/ISO standards, "
                "but **no matching information or recorded incident exists** for this query. "
                "Please verify the query terms or contact the facility safety supervisor."
            ),
            "source": "None",
            "citations": [],
            "records_found": 0
        }
