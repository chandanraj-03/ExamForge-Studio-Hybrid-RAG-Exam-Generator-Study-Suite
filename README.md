# ExamForge Studio — Hybrid RAG Exam Generator & Study Suite

An end-to-end **AI-powered Exam Paper Generator & Document Study Suite** built with **FastAPI** and **Hybrid Retrieval-Augmented Generation (RAG)**. Upload **PDF, PowerPoint (`.pptx`), or Word (`.docx`)** files to generate Bloom's Taxonomy-aligned exam papers, chat with your documents, build visual Mermaid mind maps, and study with interactive 3D flashcards.

---

## Key Features

- **Hybrid RAG Pipeline**: Combines dense **FAISS** (`all-MiniLM-L6-v2`) vector search with sparse **TF-IDF** retrieval via **Reciprocal Rank Fusion (RRF)** and **Maximal Marginal Relevance (MMR)** diversity reranking, backed by a SHA-256 disk cache (`output/cache/`).
- **Full-Document Coverage & Auto Scaling**: Divides documents into sequential segments so questions and answers cover the entire material, with an **Auto** mode that scales question counts to document length.
- **Bloom's Taxonomy & Custom Formatting**: Supports `Normal`, `Difficult`, and `Nightmare` levels across `MCQ`, `True/False`, `Fill in the Blanks`, `Short Answer`, and `Descriptive` (5–7 detailed bullet points + example).
- **Automated RAG Evaluation**: Computes per-question **Grounding %** (cosine similarity + **ROUGE-L**), **Question Diversity %**, and **Flesch Readability** (`textstat`).
- **Doc Q&A Chatbot**: Multi-turn chat with uploaded documents featuring **multi-query decomposition** for comparative questions (e.g., *"difference between CNN and ViT"*) and cited source snippets.
- **Mind Maps & Flashcards**: Generates interactive **Mermaid.js** mind maps (with SVG download) and clickable **3D flip flashcards**.
- **Flexible Exports & History**: Export **Student PDF** (questions only), **Teacher Key PDF** (with Answer Key), or editable **Word (`.docx`)**, regenerate individual questions, and reload saved papers from **History**.
- **Multi-Provider LLM Support**: Works with **Groq** (`gsk_...`), **OpenRouter** (`sk-or-...`), and **xAI** (`xai-...`) keys via `.env` or the UI **Settings** modal, with exponential-backoff retries.
- **Modern UI**: Clean Dark/Light mode workspace with drag-and-drop multi-file upload, in-browser document preview, and a stage-by-stage progress bar.

---

## Project Structure

```text
├── app.py              # FastAPI gateway, timing middleware, .env & history endpoints
├── rag_engine.py       # Multi-format extraction, FAISS cache, Hybrid RRF+MMR, LLM router, evaluation
├── exporters.py        # ReportLab PDF (Student & Teacher Key) and python-docx exporters
├── static/
│   └── index.html      # Single-page frontend (Exam Paper, Doc Q&A, Mind Map, Flashcards)
├── requirements.txt    # Python dependencies
├── .env                # Local API keys & model override (never commit secrets)
└── ARCHITECTURE.md     # System architecture diagram & module responsibilities
```

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Key
Add a **Groq**, **OpenRouter**, or **xAI** key in `.env`:
```env
GROQ_API_KEY=gsk_your_key_here
# or OPENROUTER_API_KEY=sk-or-...
# or XAI_API_KEY=xai-...
```
*(You can also add or update your key and model override anytime via **Settings** in the web UI.)*

### 3. Run the Application
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check, cached FAISS index count, and saved exam count |
| `GET` / `POST` | `/api/settings` | Read or save API key and model override to `.env` |
| `POST` | `/api/generate` | Generate exam paper, grounding metrics, PDFs, and DOCX |
| `POST` | `/api/regenerate` | Regenerate a single question and update exports |
| `POST` | `/api/chat` | Multi-turn Document Q&A with source citations |
| `POST` | `/api/mindmap` | Generate Mermaid mind map code |
| `POST` | `/api/flashcards` | Generate study flashcards |
| `GET` | `/api/history` | List or load previously generated exam papers |
| `POST` | `/api/preview-text` | Extract text preview for `.pptx` / `.docx` files |
| `GET` | `/api/download/{filename}` | Download generated Student PDF, Teacher Key PDF, or `.docx` |
