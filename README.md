# SLM: Simple LLM RAG Project

This project implements a local RAG (Retrieval-Augmented Generation) system using `llama-cpp-python` and `chromadb`.

## Project Structure

```
.
├── cli/                # Command-line interface scripts
│   ├── ingest.py       # Script to ingest documents into the vector DB
│   └── run_rag.py      # Script to run the RAG agent
├── config/             # Configuration files
│   └── settings.yaml   # Main configuration (model paths, DB settings)
├── data/               # Data directory for documents (.md, .txt, .jpeg)
├── models/             # Model directory
│   ├── llm/            # LLM models (e.g., Phi-3.5, Qwen)
│   └── embeddings/     # Embedding models (e.g., Nomic)
└── src/                # Source code
    ├── embeddings.py   # Embedding function wrapper
    ├── ingestion.py    # Document loading logic
    ├── llm_engine.py   # LLM wrapper
    └── vision_engine.py # Vision model wrapper
```

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Download Models**:
    - **LLM**: Place your GGUF LLM (e.g., `Phi-3.5-mini-instruct-Q4_K_M.gguf`) in `models/llm/`.
    - **Embedding**: Download an embedding model (e.g., `nomic-embed-text-v1.5.Q4_K_M.gguf`) and place it in `models/embeddings/`.
    - **Vision (Optional)**: If you want to process images, download a vision model (e.g., `Qwen2-VL-2B-Instruct-Q4_K_M.gguf`) and place it in `models/llm/`.

3.  **Configure**:
    - Edit `config/settings.yaml` to match your downloaded model filenames.

## Usage
conda activate slm for activating the environment with the requiremens.txt dependencies

### 1. Ingest Documents
Process files in `data/` and add them to the vector database.
```bash
python3 cli/ingest.py
```

### 2. Run RAG Agent
Ask questions about your documents.
```bash
python3 cli/run_rag.py --query "What is the porosity trend?"
```
