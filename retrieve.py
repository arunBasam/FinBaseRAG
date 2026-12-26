"""Hybrid search: BM25 (exact words) + embeddings (meaning), merged by rank."""
import json
import re
import sys

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
FILLER_WEIGHT = 0.5  # rank templated sections lower without hiding them


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower().replace(",", ""))


class Retriever:
    def __init__(self, path="chunks.jsonl"):
        with open(path, encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        texts = [c["text"] for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.model = SentenceTransformer(MODEL)
        # Rebuilt at start-up so it always matches chunks.jsonl (only seconds for 311 chunks).
        client = chromadb.PersistentClient(path="chroma_db")
        if "finbase" in [c.name for c in client.list_collections()]:
            client.delete_collection("finbase")
        self.collection = client.create_collection("finbase", metadata={"hnsw:space": "cosine"})
        self.collection.add(
            ids=[str(i) for i in range(len(texts))],
            embeddings=self.model.encode(texts, normalize_embeddings=True).tolist(),
            documents=texts)

    def search(self, query, k=5, mode="hybrid"):
        """mode is 'bm25', 'dense' or 'hybrid', so the three can be compared."""
        rankings = []
        if mode in ("bm25", "hybrid"):
            scores = self.bm25.get_scores(tokenize(query))
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            rankings.append([i for i in order[:20] if scores[i] > 0])
        if mode in ("dense", "hybrid"):
            vector = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)
            result = self.collection.query(query_embeddings=vector.tolist(), n_results=20)
            rankings.append([int(i) for i in result["ids"][0]])

        # Reciprocal Rank Fusion: uses positions, so the two score scales don't matter.
        fused = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank + 1)
        for i in fused:
            if self.chunks[i]["type"] == "filler":
                fused[i] *= FILLER_WEIGHT
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [{**self.chunks[i], "score": round(fused[i], 4)} for i in best]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is the foreclosure charge after 18 months?"
    for hit in Retriever().search(question):
        print(f"\n[{hit['score']}] {hit['file']} | Section {hit['section']} | "
              f"page {hit['page']} | {hit['type']}\n{hit['text'][:300]}")