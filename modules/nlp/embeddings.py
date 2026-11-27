"""
Semantic Embeddings & Dense Vector Retrieval Engine (NLP Module)
Provides dense vector representations of incident descriptions and safety standards.
Implements vector search index for nearest-neighbor similarity retrieval.
"""

import os
import re
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

class SemanticEmbeddingEngine:
    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_df=0.90,
            sublinear_tf=True
        )
        self.svd = TruncatedSVD(n_components=min(embedding_dim, 64), random_state=42)
        self.is_fitted = False
        self._init_base_corpus()

    def _init_base_corpus(self):
        """Initializes with base safety and incident vocabulary."""
        base_corpus = [
            "worker without hardhat helmet protective headgear in danger zone",
            "missing high visibility safety vest reflective clothing near forklift",
            "respiratory mask missing chemical solvent vapor hazard air quality",
            "eye protection safety goggles flying debris grinding metal shavings",
            "protective gloves hand safety chemical handling sharp edge",
            "safety boots steel toe footwear falling object hazard",
            "machinery vibration high temperature pump compressor motor breakdown",
            "fire smoke hazard electrical panel sparks ignition hot spot",
            "unsafe working condition oil spill trip fall hazard walkway blocked exit",
            "OSHA regulation compliance standard audit inspection incident report"
        ]
        self.fit(base_corpus)

    def fit(self, texts: List[str]):
        """Fits TF-IDF and SVD reduction to build dense semantic space."""
        if not texts or len(texts) < 2:
            return
        tfidf = self.vectorizer.fit_transform(texts)
        n_comp = min(self.embedding_dim, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
        if n_comp > 1:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            self.svd.fit(tfidf)
            self.is_fitted = True

    def get_embedding(self, text: str) -> np.ndarray:
        """Returns normalized 1D dense vector for input text."""
        if not self.is_fitted:
            self._init_base_corpus()

        tfidf = self.vectorizer.transform([text])
        if self.is_fitted and tfidf.shape[1] >= self.svd.n_components:
            dense = self.svd.transform(tfidf)[0]
        else:
            dense = tfidf.toarray()[0]

        norm = np.linalg.norm(dense)
        if norm > 0:
            return dense / norm
        return dense

class DenseVectorIndex:
    """
    Vector index supporting add, bulk index, and cosine similarity top-k search.
    """
    def __init__(self, embedding_engine: Optional[SemanticEmbeddingEngine] = None):
        self.engine = embedding_engine or SemanticEmbeddingEngine()
        self.documents: List[Dict[str, Any]] = []
        self.vectors: List[np.ndarray] = []

    def add_document(self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None):
        """Indexes a single document."""
        vec = self.engine.get_embedding(text)
        self.documents.append({
            "doc_id": doc_id,
            "text": text,
            "metadata": metadata or {}
        })
        self.vectors.append(vec)

    def build_index(self, items: List[Dict[str, Any]]):
        """Bulk builds vector index from list of {'id': ..., 'text': ..., 'metadata': ...}."""
        texts = [it["text"] for it in items]
        self.engine.fit(texts)

        self.documents = []
        self.vectors = []
        for it in items:
            self.add_document(
                doc_id=it.get("id", str(len(self.documents))),
                text=it["text"],
                metadata=it.get("metadata", {})
            )

    def search(self, query: str, top_k: int = 3, threshold: float = 0.15) -> List[Dict[str, Any]]:
        """Returns top-k most semantically similar documents with scores."""
        if not self.vectors:
            return []

        q_vec = self.engine.get_embedding(query)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []

        similarities = []
        for idx, doc_vec in enumerate(self.vectors):
            d_norm = np.linalg.norm(doc_vec)
            if d_norm > 0:
                score = float(np.dot(q_vec, doc_vec) / (q_norm * d_norm))
            else:
                score = 0.0
            similarities.append((idx, score))

        similarities.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in similarities[:top_k]:
            if score >= threshold:
                item = self.documents[idx].copy()
                item["similarity_score"] = round(score, 4)
                results.append(item)

        return results
