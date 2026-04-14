import asyncio
import os
from pathlib import Path
from typing import List, Optional

import requests
from dotenv import find_dotenv, load_dotenv
from llama_index.core.base.embeddings.base import BaseEmbedding, Embedding
from llama_index.core.bridge.pydantic import Field

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_EMBED_MODEL = "perplexity/pplx-embed-v1-0.6b"
DEFAULT_OPENROUTER_EMBED_DIMENSION = 1024

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(
    find_dotenv(filename=str(ENV_PATH), raise_error_if_not_found=False) or ENV_PATH
)


class OpenRouterEmbedding(BaseEmbedding):
    api_key: Optional[str] = Field(default=None, exclude=True)
    api_base: str = Field(default=DEFAULT_OPENROUTER_BASE_URL)
    model_name: str = Field(default=DEFAULT_OPENROUTER_EMBED_MODEL)
    timeout: float = Field(default=60.0, gt=0)

    def __init__(self, **data):
        super().__init__(**data)
        if not self.api_key:
            self.api_key = os.getenv("OPEN_ROUTER_API_KEY") or os.getenv(
                "OPENROUTER_API_KEY"
            )
        if not self.api_key:
            raise ValueError(
                "Set OPEN_ROUTER_API_KEY in your environment or .env before creating embeddings."
            )

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _embed(self, texts: List[str]) -> List[Embedding]:
        response = requests.post(
            f"{self.api_base}/embeddings",
            headers=self._headers(),
            json={
                "model": self.model_name,
                "input": [text.replace("\n", " ") for text in texts],
                "encoding_format": "float",
            },
            timeout=self.timeout,
        )
        response.raise_for_status()

        payload = response.json()
        data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
        if not data:
            raise ValueError("OpenRouter returned no embeddings.")

        return [item["embedding"] for item in data]

    def _get_query_embedding(self, query: str) -> Embedding:
        return self._embed([query])[0]

    async def _aget_query_embedding(self, query: str) -> Embedding:
        return await asyncio.to_thread(self._get_query_embedding, query)

    def _get_text_embedding(self, text: str) -> Embedding:
        return self._embed([text])[0]

    async def _aget_text_embedding(self, text: str) -> Embedding:
        return await asyncio.to_thread(self._get_text_embedding, text)

    def _get_text_embeddings(self, texts: List[str]) -> List[Embedding]:
        return self._embed(texts)

    async def _aget_text_embeddings(self, texts: List[str]) -> List[Embedding]:
        return await asyncio.to_thread(self._get_text_embeddings, texts)
