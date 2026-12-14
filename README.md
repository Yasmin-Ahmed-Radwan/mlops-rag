# Lab07 — Retrieval-Augmented Generation

**Name:** Yasmin Radwan  

## 1. Simple RAG — Company Policy

The simple application indexes four company policy records in ChromaDB.
It uses `all-MiniLM-L6-v2` to embed the records and the question, retrieves
the closest policy line, and passes it to `gemma3:4b` to generate an answer.

**Demo question:** What is the coffee machine code?  
**Observed answer:** 1234.  
**Supporting context:** The office coffee machine code is 1234.

![Simple RAG demo](simple_rag/simple_rag.png)

## 2. Advanced RAG — Frankenstein

The advanced application indexes Mary Shelley's Frankenstein from Project
Gutenberg ebook #84. Ingestion keeps paragraphs longer than 50 characters
and processes them in batches of 50. The final collection contains
**722 paragraphs**.

The app uses `nomic-embed-text` for indexing and querying. It retrieves
three passages from ChromaDB and prompts `gemma3:4b` to answer using those
passages. The interface displays both the answer and the retrieved context.

**Demo question:** Who created the monster?  
**Observed answer:** “Frankenstein” (Victor Frankenstein).  
**Supporting context:** The narrator refers to the creature as Frankenstein’s and recalls asking him how it was formed. Another retrieved passage describes seeing the creature unfinished and then in motion.

![Advanced Frankenstein RAG demo](advanced_rag/advanced_rag.png)

During an additional test, the app retrieved a relevant passage about Henry
Clerval, but the generated answer attributed a family relationship that the
passage did not support. This showed why each answer should be checked
against the retrieved context.

## 3. Bonus — Campus Services RAG

The bonus application uses three fictional campus documents about library,
shuttle, and IT services. It creates separate Chroma collections for MiniLM
and Nomic using the same documents and cosine distance. The user can switch
the embedding model in Gradio. Each model retrieves one document, and
`gemma3:4b` generates the answer from that document.

### Retrieval results

A result counted as correct when the first retrieved filename matched the
expected document for that question.

| Embedding model | Correct first results | Top-1 retrieval accuracy |
| --- | ---: | ---: |
| all-MiniLM-L6-v2 | 6/6 | 100% |
| nomic-embed-text | 6/6 | 100% |

Both models retrieved the expected document for all six questions. For
example, both returned `shuttle.txt` for the question about the last bus
departure. These scores describe retrieval on this three-document dataset.

[Full evaluation output](bonus_campus/results.txt)

**Example result:** With MiniLM selected, the app retrieved `shuttle.txt` and answered that the last shuttle leaves the main gate at 7:15 p.m. The retrieved document states the same time.

![Campus Services RAG shuttle demo](bonus_campus/bonus_rag.png)

Additional captures: [library question](bonus_campus/bonus_library.png) and [IT question](bonus_campus/bonus_it.png). In the library capture, the app retrieved the correct document and gave the 14-day borrowing period, then added an unnecessary abstention sentence. The 6/6 scores measure retrieval only.

## Setup and run

Install and start Ollama. From the project folder, set up Python and pull
the two Ollama models:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt ollama
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

The submission includes the Simple and Advanced Chroma indexes. To run
each demo, execute its command from the project folder:

| Demo | Command | Local address |
| --- | --- | --- |
| Simple RAG | `(cd simple_rag && python app/main_simple.py)` | http://127.0.0.1:8000 |
| Advanced RAG | `(cd advanced_rag && python app/main_advanced.py)` | http://127.0.0.1:8001 |
| Campus Services RAG | `python bonus_campus/app.py` | http://127.0.0.1:8002 |

To rebuild the Simple index, run `(cd simple_rag/src && python ingest.py)`.
To rebuild the Advanced index, run `(cd advanced_rag && python src/ingest_advanced.py)`.
The Campus app builds its indexes from the included files on launch.
To repeat the bonus evaluation, run `python bonus_campus/app.py --evaluate`.

## References

1. Course handout, *MLOps Lab 6.pdf*, pp. 7–15.
2. Course starter data, `simple_rag/docs/company_policy.txt`.
3. Mary Shelley, *Frankenstein*, [Project Gutenberg ebook #84](https://www.gutenberg.org/ebooks/84).
