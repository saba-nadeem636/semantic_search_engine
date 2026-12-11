
from rank_bm25 import BM25Okapi


class KeywordSearch:

    def __init__(self):
        self.bm25 = None
        self.documents = []

    def build_index(self, documents):
        self.documents = documents

        tokenized_documents = [
            doc.lower().split()
            for doc in documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

    def search(self, query, top_k=5):

        if self.bm25 is None:
            return []

        tokenized_query = query.lower().split()

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for idx in ranked_indices[:top_k]:
            if scores[idx] > 0:
                results.append({
                    "document": self.documents[idx],
                    "score": float(scores[idx])
                })

        return results
