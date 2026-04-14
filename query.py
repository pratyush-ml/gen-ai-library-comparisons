import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.faiss import FaissVectorStore

from openrouter_embedding import DEFAULT_OPENROUTER_BASE_URL, OpenRouterEmbedding

STORAGE_DIR = Path("storage")
DEFAULT_OPENROUTER_LLM_MODEL = "meta-llama/llama-3.3-70b-instruct"


def load_index():
    load_dotenv(".env")

    api_key = os.getenv("OPEN_ROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "Set OPEN_ROUTER_API_KEY in your environment or .env before querying."
        )

    embed_model = OpenRouterEmbedding()
    Settings.embed_model = embed_model

    Settings.llm = OpenAILike(
        model=DEFAULT_OPENROUTER_LLM_MODEL,
        api_key=api_key,
        api_base=DEFAULT_OPENROUTER_BASE_URL,
        is_chat_model=True,
        context_window=131072,
    )

    vector_store = FaissVectorStore.from_persist_dir(str(STORAGE_DIR))
    storage_context = StorageContext.from_defaults(
        persist_dir=str(STORAGE_DIR),
        vector_store=vector_store,
    )
    return load_index_from_storage(
        storage_context=storage_context, embed_model=embed_model
    )


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python query.py "your question"')

    query_text = " ".join(sys.argv[1:])
    index = load_index()
    query_engine = index.as_query_engine(similarity_top_k=3)
    response = query_engine.query(query_text)
    print(response)


if __name__ == "__main__":
    main()
