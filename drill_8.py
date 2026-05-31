"""Module 8 — Core Skills Drill: RAG Basics.

Three operational primitives for RAG: embed a sentence, verify a Weaviate
connection, ingest a small set of objects with externally-supplied vectors.

Submit by branching `drill-8-rag-basics`, opening a PR, pasting the PR URL
into TalentLMS → Module 8 → Core Skills Drill.
"""

import os

import numpy as np
import weaviate
from sentence_transformers import SentenceTransformer

# Load once at module level to avoid reloading on every call
_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed_text(text: str) -> np.ndarray:
    """Return a 384-dim float32 numpy vector for the input string.

    Use sentence-transformers' all-MiniLM-L6-v2.

    Hint:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        v = model.encode(text, convert_to_numpy=True).astype(np.float32)
    """
    model = _get_model()
    vector = model.encode(text, convert_to_numpy=True).astype(np.float32)
    return vector


def weaviate_ready(url: str) -> bool:
    """Return True if Weaviate at `url` is reachable and ready, else False.

    Wrap in try/except so a non-running Weaviate returns False rather than
    raising a connection error.
    """
    try:
        client = weaviate.Client(url)
        return client.is_ready()
    except Exception:
        return False


def ingest_corpus(client: weaviate.Client, class_name: str, items: list[dict]) -> int:
    """Ingest items into the named class. Return the count of ingested objects.

    Each item is {"title": str, "text": str, "vector": list[float]}.

    If the class does not exist, create it with:
      - properties: title (text), text (text, BM25-indexed)
      - vectorizer: "none"

    Use client.batch (or with client.batch as batch:) and remember to flush.
    Verify the count via:
      client.query.aggregate(class_name).with_meta_count().do()
    """
    # Create class if it doesn't already exist
    existing_classes = [c["class"] for c in client.schema.get()["classes"]]
    if class_name not in existing_classes:
        class_schema = {
            "class": class_name,
            "vectorizer": "none",
            "properties": [
                {
                    "name": "title",
                    "dataType": ["text"],
                },
                {
                    "name": "text",
                    "dataType": ["text"],
                    "moduleConfig": {
                        "text2vec-contextionary": {
                            "skip": False,
                            "vectorizePropertyName": False,
                        }
                    },
                    "indexFilterable": True,
                    "indexSearchable": True,  # enables BM25
                },
            ],
        }
        client.schema.create_class(class_schema)

    # Batch-ingest all items with their supplied vectors
    with client.batch as batch:
        batch.batch_size = 100
        for item in items:
            # Weaviate expects a plain Python list, not a numpy array
            vector = item["vector"]
            if hasattr(vector, "tolist"):
                vector = vector.tolist()

            batch.add_data_object(
                data_object={"title": item["title"], "text": item["text"]},
                class_name=class_name,
                vector=vector,
            )
    # Batch is flushed automatically on context-manager exit

    # Query aggregate count to verify and return
    result = client.query.aggregate(class_name).with_meta_count().do()
    count = result["data"]["Aggregate"][class_name][0]["meta"]["count"]
    return int(count)


if __name__ == "__main__":
    # Quick smoke test against a local Weaviate
    url = os.environ.get("WEAVIATE_URL", "http://localhost:8080")

    print("=== Task 1: embed_text ===")
    vec = embed_text("Hello, world!")
    print(f"shape={vec.shape}, dtype={vec.dtype}")
    assert vec.shape == (384,), "Wrong shape"
    assert vec.dtype == np.float32, "Wrong dtype"
    print("PASS\n")

    print("=== Task 2: weaviate_ready ===")
    ready = weaviate_ready(url)
    print(f"weaviate_ready({url!r}) -> {ready}")
    not_ready = weaviate_ready("http://localhost:19999")
    print(f"weaviate_ready('http://localhost:19999') -> {not_ready}")
    assert not_ready is False, "Should return False for unreachable URL"
    print("PASS\n")

    if ready:
        print("=== Task 3: ingest_corpus ===")
        client = weaviate.Client(url)
        test_class = "DrillSmokeTest"

        # Clean up from previous runs
        try:
            client.schema.delete_class(test_class)
        except Exception:
            pass

        sample_items = [
            {"title": "Doc A", "text": "The quick brown fox.", "vector": embed_text("The quick brown fox.").tolist()},
            {"title": "Doc B", "text": "Jumped over the lazy dog.", "vector": embed_text("Jumped over the lazy dog.").tolist()},
            {"title": "Doc C", "text": "RAG is retrieval-augmented generation.", "vector": embed_text("RAG is retrieval-augmented generation.").tolist()},
        ]

        count = ingest_corpus(client, test_class, sample_items)
        print(f"Ingested count: {count}")
        assert count == 3, f"Expected 3, got {count}"
        print("PASS")
    else:
        print("Weaviate not running locally — skipping Task 3 smoke test.")