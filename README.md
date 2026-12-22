# Hybrid ML-NLP and Agentic RAG-Based Research Assistant

A general-purpose AI Research Assistant for students, research scholars, professors, faculty members, PhD researchers, independent researchers, and working professionals. It automates academic paper collection, selection, text extraction, classical ML classification, hybrid retrieval (BM25 + ChromaDB + RRF), RAG-based grounded analysis, multi-agent literature review and gap identification, and structured PDF report generation.

## Current Progress

- **Module 1 (Completed):** Project scaffold, centralized `pyproject.toml`, environment configuration, structured logging, FastAPI core, `/health` endpoint, and `pytest` verification.

## Tech Stack (Planned)

- **Backend:** Python, FastAPI, Pydantic, SQLite + SQLAlchemy
- **Paper Collection & Parsing:** OpenAlex, Semantic Scholar, PyMuPDF
- **ML & Hybrid Retrieval:** Pandas, NumPy, Scikit-learn (TF-IDF + SVM), Sentence Transformers (`all-MiniLM-L6-v2`), BM25, ChromaDB, Reciprocal Rank Fusion (RRF)
- **RAG, Agents & Reports:** Configurable LLM API, Modular Multi-Agent Orchestrator, ReportLab
- **Frontend:** React.js, Vite, JavaScript, CSS

## Module 1 Quick Start (Backend)

1. Navigate to the backend folder and create the virtual environment:

   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the backend package and dev dependencies:

   ```powershell
   pip install -e ".[dev]"
   ```

3. Run the FastAPI server:

   ```powershell
   uvicorn app.main:app --reload
   ```

   Then visit `http://127.0.0.1:8000/health` or `http://127.0.0.1:8000/docs`.

4. Run the automated tests:

   ```powershell
   pytest
   ```
