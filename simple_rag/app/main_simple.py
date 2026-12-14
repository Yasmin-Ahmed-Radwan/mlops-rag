import os
import gradio as gr # type: ignore
import requests
import chromadb # type: ignore
from chromadb.utils import embedding_functions # type: ignore

# Connect to the SAME database using the SAME embedding function
# relative to this file so it works no matter where you run it from
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..",
                        "db_simple")

client = chromadb.PersistentClient(path=DB_PATH)
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_collection(name="policy", embedding_function=ef) # type: ignore

def query_simple(question):
    # 1. Retrieve: Find the 1 most similar document (Cosine Similarity Search)
    results = collection.query(query_texts=[question], n_results=1)
    context = results['documents'][0][0] # type: ignore
    print(results)
    # 2. Augment: Create the prompt
    prompt = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
    
    # 3. Generate: Ask Ollama (using Qwen 3.5)
    response = requests.post("http://localhost:11434/api/generate", 
                            json={"model": "gemma3:4b", "prompt": prompt, "stream": False})
    return response.json().get("response", "Error"), context

# Create two separate boxes with labels
gui = gr.Interface(
    fn=query_simple, 
    inputs="text", 
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used")], 
    title="Simple RAG"
)
gui.launch(server_port=8000)