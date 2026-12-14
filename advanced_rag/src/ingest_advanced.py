from pathlib import Path
import re

import chromadb
import requests
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

ROOT = Path(__file__).resolve().parents[1]
BOOK_URL = "https://www.gutenberg.org/cache/epub/84/pg84.txt"
BATCH_SIZE = 50


def main():
    print("Downloading Frankenstein from Project Gutenberg...", flush=True)
    response = requests.get(BOOK_URL, timeout=60)
    response.raise_for_status()
    lines = response.content.decode("utf-8-sig").splitlines()

    start = next(
        (i for i, line in enumerate(lines)
         if line.startswith("*** START OF THE PROJECT GUTENBERG EBOOK")),
        None,
    )
    end = next(
        (i for i, line in enumerate(lines)
         if line.startswith("*** END OF THE PROJECT GUTENBERG EBOOK")),
        None,
    )
    if start is None or end is None or end <= start:
        raise RuntimeError("Could not find the book boundaries.")

    book = "\n".join(lines[start + 1:end])
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n[ \t]*\n", book)]
    chunks = [p for p in paragraphs if len(p) > 50]
    if not chunks:
        raise RuntimeError("No book paragraphs were found.")

    client = chromadb.PersistentClient(path=str(ROOT / "db_advanced"))
    collection = client.get_or_create_collection(
        name="frankenstein",
        embedding_function=OllamaEmbeddingFunction(
            model_name="nomic-embed-text",
            url="http://localhost:11434/api/embeddings",
        ),
        configuration={"hnsw": {"space": "cosine"}},
    )

    print(f"Found {len(chunks)} paragraphs.", flush=True)
    for offset in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[offset:offset + BATCH_SIZE]
        ids = [f"paragraph_{i}" for i in range(offset, offset + len(batch))]
        collection.upsert(documents=batch, ids=ids)
        print(f"Indexed {offset + len(batch)}/{len(chunks)} paragraphs.", flush=True)

    print(f"Done. Collection contains {collection.count()} paragraphs.")


if __name__ == "__main__":
    main()
