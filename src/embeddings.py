
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


class SemanticSearch:

    def __init__(self):
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.index = None
        self.documents = []

    def build_index(self, documents):
        self.documents = documents

        embeddings = self.model.encode(
            documents,
            convert_to_numpy=True
        ).astype("float32")

        faiss.normalize_L2(embeddings)

        self.index = faiss.IndexFlatIP(
            embeddings.shape[1]
        )

        self.index.add(embeddings)

    def search(self, query, top_k=5):

        if self.index is None:
            return []

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        ).astype("float32")

        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(
            query_embedding, top_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append({
                    "document": self.documents[idx],
                    "score": float(score)
                })

        return results
