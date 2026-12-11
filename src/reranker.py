
from sentence_transformers import CrossEncoder


class ReRanker:

    def __init__(self):
        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def rerank(self, query, results, top_k=5):

        if not results:
            return []

        pairs = [
            (query, result["document"])
            for result in results
        ]

        scores = self.model.predict(pairs)

        reranked_results = []

        for result, score in zip(results, scores):
            reranked_results.append({
                "document": result["document"],
                "score": float(score)
            })

        reranked_results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return reranked_results[:top_k]
