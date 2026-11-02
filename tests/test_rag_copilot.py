"""
Unit tests for Industrial RAG Engine & Machinery Diagnostic Assistant.
"""

import unittest
from copilot.rag_engine import IndustrialRAGEngine
from copilot.diagnostic_assistant import MachineryDiagnosticAssistant

class TestRAGCopilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = IndustrialRAGEngine(kb_dir="data/knowledge_base")
        cls.diag = MachineryDiagnosticAssistant(cls.rag)

    def test_kb_indexing(self):
        """Verify knowledge base files were parsed and chunked."""
        self.assertGreater(len(self.rag.chunks), 3)
        self.assertIsNotNone(self.rag.tfidf_matrix)

    def test_rag_retrieval(self):
        """Verify search query returns relevant passages and citations."""
        query = "What is the standard ISO 10816 vibration limit for Zone D?"
        matches = self.rag.search(query, top_k=2)
        self.assertGreater(len(matches), 0)
        self.assertIn("iso_10816_vibration_standards.md", matches[0]["source_file"])
        self.assertGreater(matches[0]["similarity_score"], 0.1)

    def test_diagnostic_assistant(self):
        """Verify diagnostic assistant detects critical vibration and associates SOPs."""
        res = self.diag.diagnose_sensor_readings(
            machine_name="Test Pump 01",
            vibration_rms=7.8,
            bearing_temp=92.0,
            discharge_pressure=3.5,
            acoustic_noise=94.0,
            motor_current=25.0
        )
        self.assertEqual(res["overall_severity"], "CRITICAL")
        self.assertGreater(len(res["findings"]), 0)
        self.assertGreater(len(res["probable_root_causes"]), 0)
        self.assertGreater(len(res["recommended_actions"]), 0)

if __name__ == "__main__":
    unittest.main()
