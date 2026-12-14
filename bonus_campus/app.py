import argparse
from pathlib import Path

import chromadb
import gradio as gr
import requests
from chromadb.utils.embedding_functions import (
    OllamaEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
)

ROOT = Path(__file__).resolve().parent
OLLAMA = "http://127.0.0.1:11434"


def build_indexes():
    files = sorted((ROOT / "docs").glob("*.txt"))
    if not files:
        raise RuntimeError("Add the campus text files in bonus_campus/docs.")

    ids = [file.name for file in files]
    documents = [file.read_text(encoding="utf-8").strip() for file in files]
    client = chromadb.PersistentClient(path=str(ROOT / "db"))
    models = {
        "MiniLM": SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2",
        ),
        "Nomic": OllamaEmbeddingFunction(
            model_name="nomic-embed-text",
            url=f"{OLLAMA}/api/embeddings",
        ),
    }

    collections = {}
    for name, embedder in models.items():
        collection = client.get_or_create_collection(
            name=f"campus_{name.lower()}",
            embedding_function=embedder,
            configuration={"hnsw": {"space": "cosine"}},
        )
        collection.upsert(ids=ids, documents=documents)
        collections[name] = collection
        print(f"{name}: indexed {len(documents)} campus documents.", flush=True)
    return collections


def retrieve(collection, question):
    result = collection.query(query_texts=[question], n_results=1)
    return result["ids"][0][0], result["documents"][0][0]


def evaluate(collections):
    questions = [
        ("How long can I keep a borrowed book?", "library.txt"),
        ("Can I book a room to study with friends?", "library.txt"),
        ("When does the final bus leave the main gate?", "shuttle.txt"),
        ("What do I need to board the bus?", "shuttle.txt"),
        ("Who can help me get back into my student account?", "it.txt"),
        ("Where can I go for help with the portal?", "it.txt"),
    ]

    for name, collection in collections.items():
        correct = 0
        print(f"\n{name}")
        for question, expected in questions:
            filename, _ = retrieve(collection, question)
            correct += filename == expected
            print(f"{question} -> {filename} (expected {expected})")
        print(f"Top-1 retrieval accuracy: {correct}/{len(questions)}")


def launch(collections):
    def answer(question, model):
        if not question.strip():
            return "Enter a question.", "", ""

        filename, context = retrieve(collections[model], question)
        prompt = (
            "Answer in one or two sentences using only the campus document below. "
            "If it does not contain the answer, say: "
            "I couldn't find that in the retrieved document.\n\n"
            f"Document:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        try:
            response = requests.post(
                f"{OLLAMA}/api/generate",
                json={
                    "model": "gemma3:4b",
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0},
                },
                timeout=(5, 180),
            )
            data = response.json()
        except (requests.RequestException, ValueError) as error:
            return f"Ollama request failed: {error}", filename, context

        if not response.ok:
            return data.get("error", f"Ollama HTTP {response.status_code}"), filename, context
        return data.get("response", "").strip(), filename, context

    gr.Interface(
        fn=answer,
        inputs=[
            gr.Textbox(label="Question"),
            gr.Dropdown(["MiniLM", "Nomic"], value="MiniLM", label="Embedding model"),
        ],
        outputs=[
            gr.Textbox(label="Answer"),
            gr.Textbox(label="Retrieved document"),
            gr.Textbox(label="Context Used", lines=6),
        ],
        title="Campus Services RAG",
        examples=[
            ["How long can I keep a borrowed book?", "MiniLM"],
            ["When does the final bus leave the main gate?", "Nomic"],
        ],
    ).launch(server_name="127.0.0.1", server_port=8002)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    collections = build_indexes()
    if args.evaluate:
        evaluate(collections)
    else:
        launch(collections)
