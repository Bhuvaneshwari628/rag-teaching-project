from embedder import Embedder
from retriever import Retriever

class RAGPipeline:
    """
    Local RAG pipeline WITHOUT OpenAI API.
    Performs:
    - chunking
    - embedding
    - retrieval
    - local context-based answer generation
    """

    def __init__(self):
        self.embedder = Embedder()
        self.retriever = None

    def chunk_text(self, text, chunk_size=200):
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunks.append(" ".join(words[i:i + chunk_size]))
        return chunks

    def build_knowledge_base(self, path_to_text):
        with open(path_to_text, "r") as f:
            raw_text = f.read()

        chunks = self.chunk_text(raw_text)
        embeddings = self.embedder.embed_text(chunks)

        self.retriever = Retriever(embedding_dim=embeddings.shape[1])
        self.retriever.build_index(embeddings, chunks)

        return chunks

    def retrieve_context(self, query, top_k=3):
        query_vec = self.embedder.embed_text([query])
        results = self.retriever.retrieve(query_vec, top_k)
        return results

    def generate_answer(self, query, context_chunks):
        """Generate a simple answer using retrieved context (NO OpenAI)."""

        context_text = "\n\n".join([c[0] for c in context_chunks])

        answer = f"""
Local RAG Answer (NO OpenAI API Used):

QUESTION:
{query}

ANSWER (based on retrieved context only):
{context_text}

(This answer was generated locally using embeddings + retrieval.)
"""
        return answer

    def run(self, query, top_k=3):
        context = self.retrieve_context(query, top_k)
        answer = self.generate_answer(query, context)
        return answer, context
