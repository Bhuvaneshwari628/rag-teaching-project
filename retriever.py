import faiss
import numpy as np

class Retriever:
    def __init__(self, embedding_dim):
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.text_chunks = []

    def build_index(self, embeddings, chunks):
        self.index.add(embeddings)
        self.text_chunks = chunks

    def retrieve(self, query_embedding, top_k=3):
        distances, indices = self.index.search(query_embedding, top_k)
        results = []
        for i in range(top_k):
            chunk_index = indices[0][i]
            results.append((self.text_chunks[chunk_index], float(distances[0][i])))
        return results
