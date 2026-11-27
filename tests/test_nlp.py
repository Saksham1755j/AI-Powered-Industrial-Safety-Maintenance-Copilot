"""
Unit Tests for NLP Intelligence Module
"""

import os
import unittest
from modules.database.models import Incident
from modules.database.db_manager import DatabaseManager
from modules.nlp.incident_classifier import IncidentClassifier
from modules.nlp.report_generator import IncidentReportGenerator
from modules.nlp.embeddings import SemanticEmbeddingEngine, DenseVectorIndex
from modules.nlp.chatbot import IndustrialSafetyChatbot

class TestNLPModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_db_path = "data/test_nlp_incidents.db"
        cls.db = DatabaseManager(db_path=cls.test_db_path)
        cls.db.clear_all()

        # Seed sample incident for RAG testing
        cls.sample_inc = Incident(
            incident_id="INC-NLP-01",
            timestamp="2026-11-04 12:00:00",
            category="PPE violation",
            severity="HIGH",
            violation_type="Missing Hardhat Helmet",
            confidence=0.91,
            evidence_path="",
            description="Operator found working on crane runway without helmet",
            preventive_action="Mandatory safety helmet checkpoint"
        )
        cls.db.insert_incident(cls.sample_inc)

        cls.classifier = IncidentClassifier()
        cls.reporter = IncidentReportGenerator()
        cls.chatbot = IndustrialSafetyChatbot(db_manager=cls.db)

    @classmethod
    def tearDownClass(cls):
        try:
            if os.path.exists(cls.test_db_path):
                os.remove(cls.test_db_path)
        except Exception:
            pass

    def test_incident_classification(self):
        """Verifies text classification returns valid category and probabilities."""
        text = "Worker entered area without hard hat or helmet"
        res = self.classifier.predict(text)
        self.assertIn("category", res)
        self.assertIn("confidence", res)
        self.assertIn("probabilities", res)
        self.assertGreater(res["confidence"], 0.0)

    def test_report_generation(self):
        """Verifies report generation produces structured markdown and CAPA."""
        rep = self.reporter.generate_single_incident_report(self.sample_inc)
        self.assertIn("markdown", rep)
        self.assertIn("governing_standard", rep)
        self.assertIn("summary", rep)
        self.assertIn(self.sample_inc.incident_id, rep["markdown"])
        self.assertIn("OSHA", rep["governing_standard"])

    def test_embeddings_and_vector_index(self):
        """Verifies dense embeddings and vector similarity search."""
        index = DenseVectorIndex()
        index.add_document("doc1", "worker without safety helmet", {"tag": "helmet"})
        index.add_document("doc2", "high vibration in pump bearing", {"tag": "machinery"})

        matches = index.search("person missing helmet", top_k=1)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["doc_id"], "doc1")
        self.assertGreater(matches[0]["similarity_score"], 0.2)

    def test_chatbot_factual_retrieval(self):
        """Verifies chatbot answers factual questions from SQLite."""
        # Query known incident
        ans = self.chatbot.answer_query("How many helmet violations occurred today?")
        self.assertIn("records_found", ans)
        self.assertIn("1", ans["answer"])

        # Query highest severity
        ans_sev = self.chatbot.answer_query("Which incident had the highest severity?")
        self.assertIn("INC-NLP-01", ans_sev["answer"])

        # Query absent topic (must explicitly state unavailability)
        ans_absent = self.chatbot.answer_query("Tell me about radiation leaks from reactor 4")
        self.assertIn("no matching information", ans_absent["answer"].lower())

if __name__ == "__main__":
    unittest.main()
