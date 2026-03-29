# 🤖 Conversational RAG Pipeline (Gemini + FAISS)

A professional, end-to-end Retrieval-Augmented Generation (RAG) pipeline designed for local document intelligence and persistent "one-to-one" communication.

---

## 🏛️ System Architecture: Who does What?

Each module in this project has a specific, critical role. Here is the "Spoon-Feeding" breakdown of our architecture:

### 1. **The Gatekeeper** (`src/rag_pipeline/config.py`)
- **Purpose**: Loads your `.env` variables (API Keys).
- **Why?**: To keep your secrets (API Keys) out of the code and provide a centralized check to ensure the system doesn't crash due to missing credentials.

### 2. **The Reader** (`src/rag_pipeline/ingestion.py`)
- **Purpose**: Detects and reads files (PDF/Text).
- **Why?**: Converts binary data (PDF) into raw text that Python can manipulate. We use `PyPDFLoader` for its stability on Windows systems.

### 3. **The Slicer** (`src/rag_pipeline/chunking.py`)
- **Purpose**: Breaks documents into 1000-character chunks with a 100-character overlap.
- **Why?**: AI models have a "context window" limit. Smaller chunks ensure the AI only processes relevant parts of your document, improving speed and accuracy.

### 4. **The Memory Bank** (`src/rag_pipeline/vectorstore.py`)
- **Purpose**: Converts text into numbers (Embeddings) and stores them in a **FAISS** index.
- **Why?**: Traditional databases can't search for "meaning." FAISS (Vector DB) allows us to find chunks that are *semantically similar* to your question.

### 5. **The Brain** (`src/rag_pipeline/generator.py`)
- **Purpose**: Orchestrates the final answer using **Gemini 1.5 Flash**.
- **Why?**: It combines the retrieved context with your question and **Chat History** to provide a persistent, "one-to-one" conversational experience.

---

## 🚀 Getting Started

### 1. Installation
We use `uv` for ultra-fast, professional dependency management.
```bash
uv pip install -r requirements.txt
```

### 2. Configuration
Create a `.env` file with your credentials:
```env
GEMINI_API_KEY=your_key_here
```

### 3. Execution Flow
- **Ingest**: `uv run main.py --ingest data/raw/your_file.pdf` (Processes the data).
- **Chat**: `uv run main.py --chat` (Starts the one-to-one conversation).

---
*This structure ensures maximum modularity, making it easy to swap models or update processing logic in the future.*
