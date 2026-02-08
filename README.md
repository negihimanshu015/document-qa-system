# Document Q&A AI Agent

A lightweight, enterprise-ready AI agent designed for efficient document ingestion, processing, and question-answering using the Gemini 2.5 Flash LLM. This project demonstrates high-accuracy PDF content extraction, RAG (Retrieval-Augmented Generation), and integration with external tools like arXiv.

## Project Overview

This agent is built to handle complex document queries by processing PDFs into structured data (text, tables, references, images) and leveraging semantic search to provide accurate, context-aware answers. It features a robust architecture with FastAPI, Docker support, and enterprise-grade features like rate limiting and structured logging.

**Key Capabilities:**
*   **Multi-Modal Ingestion**: Parses PDFs to extract text, tables, and images. preserved.
*   **Intelligent Q&A**: Uses Gemini 2.5 Flash for high-quality, reasoned responses based on document context.
*   **Semantic Search**: Implements RAG using vector embeddings to find the most relevant sections of documents..
*   **Enterprise Ready**: Includes Docker composition, rate limiting context-aware logging, and modular design.

## Features

-   **Document Ingestion Pipeline**:
    -   Extracts titles, abstracts, sections, and references.
    -   Preserves table structures and extracts images as artifacts.
    -   Generates vector embeddings for semantic retrieval.
-   **Advanced Query Engine**:
    -   Direct content lookup ("What is the conclusion of Paper X?").
    -   Summarization ("Summarize the methodology...").
    -   Specific data extraction ("What are the F1 scores?").
-   **ArXiv Research Tool**:
    -   Dedicated endpoint to search arXiv and answer questions based on the latest papers.
-   **Tech Stack**:
    -   **Backend**: Python 3.10+, FastAPI
    -   **LLM**: Google Gemini 2.5 Flash
    -   **Vector Store**: FAISS (CPU) / MongoDB (Hybrid storage)
    -   **PDF Processing**: PyMuPDF, pdfplumber
    -   **Deployment**: Docker & Docker Compose

## Setup & Installation

### Prerequisites
-   Python 3.10 or higher
-   Docker & Docker Compose (optional, for containerization)
-   Gemini API Key (Get one from [Google AI Studio](https://aistudio.google.com/))

### 1. Clone the Repository
```bash
git clone https://github.com/negihimanshu015/document-qa-system.git
```

### 2. Environment Configuration
Create a `.env` file in the root directory:
```bash
cp .env.example .env
```
Update `.env` with your API key:
```ini
GEMINI_API_KEY=your_actual_api_key_here
STORAGE_TYPE=local # or mongodb
LOG_LEVEL=INFO
```

### 3. Local Installation
```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Running the Application
```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```
The API will be available at `http://localhost:8000`.
Access the **Swagger UI** documentation at `http://localhost:8000/docs`.

### 5. Running with Docker (Recommended)
```bash
docker-compose up --build
```
This enables the full stack including MongoDB (if configured) and ensures a consistent environment.

## Usage Guide

### 1. Ingest a Document
Upload a PDF file to be processed and indexed.
**Endpoint**: `POST /ingest`
```bash
curl -X 'POST' \
  'http://localhost:8000/ingest' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'file=@path/to/your/research_paper.pdf'
```

### 2. Ask a Question
Query the uploaded documents.
**Endpoint**: `POST /query`
```json
{
  "query": "What is the primary methodology described in the paper regarding transformer efficiency?"
}
```

### 3. Search ArXiv
Live search and Q&A on arXiv papers.
**Endpoint**: `POST /arxiv`
```json
{
  "query": "What are the latest advancements in multimodal LLMs?"
}
```

## Project Structure
```
├── config/             # Application settings & environment handling
├── src/
│   ├── api/            # FastAPI application (routers, dependencies)
│   ├── ingestion/      # PDF parsing & processing pipeline
│   ├── extraction/     # Content cleaning & structuring
│   ├── llm/            # Gemini client & embedding logic
│   ├── storage/        # Document & Vector stores (Local/MongoDB)
│   └── functions/      # External tool integrations (ArXiv, etc.)
├── tests/              # Unit & Integration tests
├── data/               # Local storage for docs/vectors 
├── Dockerfile          # Container definition
└── docker-compose.yml  # Orchestration
```

## Testing

Run the comprehensive test suite to verify functionality:
```bash
$env:PYTHONPATH = "."; pytest
```

For verbose output:
```bash
$env:PYTHONPATH = "."; pytest -v
```

*Tests cover ingestion logic, API endpoints, rate limiting, and vector store operations.*

## Security & Optimization
-   **Rate Limiting**: specific limits configurable per endpoint.
-   **Input Validation**: Strict Pydantic models for all API inputs.
-   **Error Handling**: Granular exception handling for PDF parsing and LLM errors.
