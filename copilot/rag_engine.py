"""
Industrial Safety & Maintenance RAG Engine
Loads OSHA regulations, ISO vibration standards, and machinery SOPs,
indexes them with TF-IDF vectorization and cosine similarity retrieval,
and extracts verified industrial answers with source citations.
"""

import os
import re
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class IndustrialRAGEngine:
    def __init__(self, kb_dir: str = "data/knowledge_base"):
        self.kb_dir = kb_dir
        self.chunks: List[Dict[str, Any]] = []
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            stop_words="english",
            max_df=0.85,
            sublinear_tf=True
        )
        self.tfidf_matrix = None
        self._index_knowledge_base()

    def _index_knowledge_base(self):
        """Reads all markdown and text files in the knowledge base and splits them into sections."""
        if not os.path.exists(self.kb_dir):
            os.makedirs(self.kb_dir, exist_ok=True)

        docs = []
        for root, _, files in os.walk(self.kb_dir):
            for file in files:
                if file.endswith((".md", ".txt")):
                    path = os.path.join(root, file)
                    try:
                        with open(path, "r", encoding="utf-8") as f:
                            content = f.read()
                        doc_chunks = self._chunk_document(file, content)
                        docs.extend(doc_chunks)
                    except Exception as e:
                        print(f"Error indexing {path}: {e}")

        self.chunks = docs
        if self.chunks:
            corpus = [c["text"] for c in self.chunks]
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def _chunk_document(self, filename: str, content: str) -> List[Dict[str, Any]]:
        """Splits markdown content into semantic chunks based on headers."""
        sections = re.split(r"\n(?=#{1,3}\s)", content)
        chunks = []
        for sec in sections:
            sec_clean = sec.strip()
            if not sec_clean:
                continue

            lines = sec_clean.split("\n")
            header = lines[0].replace("#", "").strip() if lines else "General Reference"
            body = "\n".join(lines[1:]).strip() if len(lines) > 1 else lines[0]

            chunks.append({
                "source_file": filename,
                "header": header,
                "text": f"{header}\n{body}",
                "summary": body[:200] + ("..." if len(body) > 200 else "")
            })
        return chunks

    def search(self, query: str, top_k: int = 3, threshold: float = 0.08) -> List[Dict[str, Any]]:
        """
        Retrieves top-k most relevant passages for an engineering query with cosine similarity scores.
        """
        if not self.chunks or self.tfidf_matrix is None:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []

        for idx in top_indices:
            score = float(similarities[idx])
            if score >= threshold:
                chunk = self.chunks[idx].copy()
                chunk["similarity_score"] = round(score, 4)
                results.append(chunk)

        return results

    def query_copilot(self, query: str) -> Dict[str, Any]:
        """
        Executes search and formats a synthesized engineering response with exact citations.
        """
        matches = self.search(query, top_k=3)

        if not matches:
            return {
                "query": query,
                "answer": (
                    "I could not locate an exact match in the OSHA/ISO knowledge base for this query. "
                    "Please verify machinery specifications or contact the on-duty Industrial Safety Officer."
                ),
                "citations": [],
                "confidence": 0.0
            }

        best_match = matches[0]
        citations = [
            f"{m['source_file']} -> {m['header']} (Relevance: {m['similarity_score']*100:.1f}%)"
            for m in matches
        ]

        # Extract synthesis response
        synthesis = f"**Industrial Reference: {best_match['header']}**\n\n"
        synthesis += f"{best_match['text']}\n\n"
        if len(matches) > 1:
            synthesis += "**Related Protocols & Context:**\n"
            for m in matches[1:]:
                synthesis += f"- **{m['header']}** ({m['source_file']}): {m['summary']}\n"

        return {
            "query": query,
            "answer": synthesis,
            "citations": citations,
            "confidence": best_match["similarity_score"]
        }
