from langchain_core.embeddings import Embeddings
from ollama import Client


class EmbeddingGemma(Embeddings):

    def __init__(self, host: str = "http://localhost:11434", model: str = "embeddinggemma"):
        self.client = Client(host=host)
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:

        formatted_texts = [
            f"title: none | text: {text}"
            for text in texts
        ]

        response = self.client.embed(
            model=self.model,
            input=formatted_texts,
            truncate=False
        )

        return response.embeddings

    def embed_query(self, text: str) -> list[float]:

        response = self.client.embed(
            model=self.model,
            input=f"task: search result | query: {text}",
            truncate=False
        )

        return response.embeddings[0]