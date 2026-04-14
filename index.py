import json
from pathlib import Path

import faiss
from dotenv import load_dotenv
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.faiss import FaissVectorStore

from openrouter_embedding import (
    DEFAULT_OPENROUTER_EMBED_DIMENSION,
    OpenRouterEmbedding,
)

STORAGE_DIR = Path("storage")
CONVERSATIONS_FILE = Path("conversations.json")


def get_documents_from_file(file_path: Path) -> list[Document]:
    """
    Reads a JSON file containing conversations and returns a list of Document objects.
    The Document objects contain the conversation text and metadata
    Document Objects are an inherent property of llama index library
    """
    with file_path.open("rt", encoding="utf-8") as file_handle:
        conversations = json.load(file_handle)

    return [
        Document(
            text=item["conversation"],
            metadata={
                "conversation_id": item["conversation_id"],
                "customer_name": item.get("customer_name"),
                "agent_name": item.get("agent_name"),
                "policy_number": item.get("policy_number"),
                "summary": item.get("summary"),
            },
        )
        for item in conversations
    ]


def build_index() -> VectorStoreIndex:
    load_dotenv(".env")

    embed_model = OpenRouterEmbedding()
    Settings.embed_model = embed_model

    faiss_index = faiss.IndexFlatL2(DEFAULT_OPENROUTER_EMBED_DIMENSION)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    documents = get_documents_from_file(CONVERSATIONS_FILE)

    index = VectorStoreIndex.from_documents(
        documents=documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[SentenceSplitter(chunk_size=350, chunk_overlap=50)],
    )
    index.storage_context.persist(persist_dir=str(STORAGE_DIR))
    return index


def main() -> None:
    documents = get_documents_from_file(CONVERSATIONS_FILE)
    build_index()
    print(f"Indexed {len(documents)} conversations into {STORAGE_DIR}")


if __name__ == "__main__":
    main()
