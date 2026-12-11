
class HybridSearch:

    def __init__(self, semantic_search, keyword_search):
        self.semantic_search = semantic_search
        self.keyword_search = keyword_search

    def search(self, query, top_k=5):

        semantic_results = self.semantic_search.search(
            query, top_k=top_k
        )

        keyword_results = self.keyword_search.search(
            query, top_k=top_k
        )

        # Reciprocal Rank Fusion (RRF)
        scores = {}
        documents = {}

        for results in [semantic_results, keyword_results]:

            for rank, result in enumerate(results, start=1):

                doc = result["document"]

                scores[doc] = scores.get(doc, 0) + (
                    1 / (60 + rank)
                )

                documents[doc] = doc

        ranked_results = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            {
                "document": documents[doc],
                "score": score
            }
            for doc, score in ranked_results[:top_k]
        ]
