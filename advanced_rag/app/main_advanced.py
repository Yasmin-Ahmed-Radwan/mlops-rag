import gradio as gr
import requests
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "db_advanced"
client = chromadb.PersistentClient(path=str(DB_PATH))

# Must use EXACT same embedding setup as ingestion
ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text", url="http://localhost:11434/api/embeddings"
)
collection = client.get_collection(name="frankenstein", embedding_function=ef)  # type: ignore


def query_advanced(question):
    # Retrieve top 3 chunks
    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])  # type: ignore

    prompt = f"Using ONLY this context:\n{context}\n\nAnswer: {question}"

    # Generate using Gemma 3
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "gemma3:4b", "prompt": prompt, "stream": False},
    )
    return response.json().get("response", "Error"), context


gui = gr.Interface(
    fn=query_advanced,
    inputs="text",
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used", lines=25)],
    title="Frankenstein RAG",
    description="Ask a question. Uses Ollama for Embeddings (Nomic) and Generation (Gemma)."
)
gui.launch(server_port=8001)




# Who is Henry Clerval?