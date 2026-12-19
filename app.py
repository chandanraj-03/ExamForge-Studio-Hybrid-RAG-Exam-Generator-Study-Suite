import json
import logging
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv, set_key
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from exporters import export_exam_docx, export_exam_pdf
from rag_engine import (
    CACHE_DIR,
    answer_document_question,
    compute_quality_metrics,
    extract_document_text,
    generate_exam_paper,
    generate_flashcards,
    generate_mindmap,
    regenerate_single_question,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("app")

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE)
UPLOAD_DIR = BASE_DIR / "output" / "uploads"
GENERATED_DIR = BASE_DIR / "output" / "generated"
STATIC_DIR = BASE_DIR / "static"
SETTINGS_FILE = BASE_DIR / "output" / "settings.json"
HISTORY_FILE = BASE_DIR / "output" / "history.json"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
GENERATED_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS = {".pdf", ".pptx", ".docx"}


def _load_settings() -> Dict:
    if SETTINGS_FILE.exists():
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _get_api_key() -> str:
    load_dotenv(ENV_FILE, override=False)
    for var in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "XAI_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return _load_settings().get("groq_api_key", "").strip()


def _load_history() -> List[Dict]:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_history(history: List[Dict]) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(history[:25], indent=2), encoding="utf-8")


def _export_all_formats(exam_data: Dict, run_id: str) -> Dict:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    student_pdf = f"student_{run_id}.pdf"
    teacher_pdf = f"teacher_{run_id}.pdf"
    word_docx = f"exam_{run_id}.docx"
    export_exam_pdf(exam_data, str(GENERATED_DIR / student_pdf), include_answers=False)
    export_exam_pdf(exam_data, str(GENERATED_DIR / teacher_pdf), include_answers=True)
    export_exam_docx(exam_data, str(GENERATED_DIR / word_docx))
    exam_data["student_pdf_url"] = f"/api/download/{student_pdf}"
    exam_data["teacher_pdf_url"] = f"/api/download/{teacher_pdf}"
    exam_data["docx_url"] = f"/api/download/{word_docx}"
    return exam_data


app = FastAPI(title="AI Exam Paper Generator (RAG)")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.get("/api/health")
def health_check():
    cached_indexes = len(list(CACHE_DIR.glob("*.faiss"))) if CACHE_DIR.exists() else 0
    return {
        "status": "ok",
        "api_key_configured": bool(_get_api_key()),
        "cached_indexes": cached_indexes,
        "saved_exams": len(_load_history()),
    }


@app.get("/", response_class=HTMLResponse)
def serve_home():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return index_file.read_text(encoding="utf-8")


@app.get("/api/settings")
def get_settings():
    saved = _load_settings()
    key = _get_api_key()
    model = os.environ.get("MODEL_NAME", "").strip() or saved.get("model_name", "")
    return {"has_api_key": bool(key), "model_name": model}


@app.post("/api/settings")
def update_settings(groq_api_key: str = Form(""), model_name: str = Form("")):
    key = groq_api_key.strip() or _get_api_key()
    if not key:
        raise HTTPException(status_code=400, detail="API key cannot be empty.")

    if not ENV_FILE.exists():
        ENV_FILE.write_text("", encoding="utf-8")

    env_var = "OPENROUTER_API_KEY" if key.startswith("sk-or-") else ("XAI_API_KEY" if key.startswith("xai-") else "GROQ_API_KEY")
    set_key(str(ENV_FILE), env_var, key)
    set_key(str(ENV_FILE), "MODEL_NAME", model_name.strip())
    os.environ[env_var] = key
    os.environ["MODEL_NAME"] = model_name.strip()

    new_settings = {"groq_api_key": key, "model_name": model_name.strip()}
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(new_settings, indent=2), encoding="utf-8")
    return {"status": "saved", "has_api_key": True, "model_name": new_settings["model_name"]}


@app.post("/api/generate")
async def api_generate(
    files: List[UploadFile] = File(...),
    difficulty: str = Form("Difficult"),
    question_types: str = Form('["MCQ","Short Answer"]'),
    questions_per_type: int = Form(5),
    exam_title: str = Form("AI-Generated Examination Paper"),
    topic_filter: str = Form(""),
    institution: str = Form(""),
    course_code: str = Form(""),
    duration: str = Form("2 Hours"),
    custom_marks: str = Form("{}"),
    groq_api_key: str = Form(""),
):
    api_key = groq_api_key.strip() or _get_api_key()
    if not api_key:
        raise HTTPException(status_code=400, detail="API Key is required. Configure it in Settings.")

    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF, PPTX, or DOCX file.")

    try:
        q_types: List[str] = json.loads(question_types)
        if not q_types:
            raise ValueError("Select at least one question type.")
        marks_dict = json.loads(custom_marks) if custom_marks else {}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid configuration: {exc}")

    run_id = uuid.uuid4().hex[:8]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []
    for f_upload in files:
        ext = Path(f_upload.filename).suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported file: {f_upload.filename}. Use PDF, PPTX, or DOCX.")
        dest = UPLOAD_DIR / f"{run_id}_{Path(f_upload.filename).name}"
        with open(dest, "wb") as out:
            out.write(await f_upload.read())
        saved_paths.append(str(dest))

    model_name = _load_settings().get("model_name", "")
    try:
        exam_data = generate_exam_paper(
            pdf_paths=saved_paths,
            difficulty=difficulty,
            question_types=q_types,
            questions_per_type=0 if questions_per_type <= 0 else max(1, min(15, questions_per_type)),
            groq_api_key=api_key,
            model_name=model_name,
            exam_title=exam_title.strip() or "AI-Generated Examination Paper",
            topic_filter=topic_filter.strip(),
            institution=institution.strip(),
            course_code=course_code.strip(),
            duration=duration.strip(),
            custom_marks=marks_dict,
        )
        exam_data["id"] = run_id
        exam_data["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        _export_all_formats(exam_data, run_id)

        history = _load_history()
        history.insert(0, exam_data)
        _save_history(history)
        return exam_data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


class RegenerateReq(BaseModel):
    exam_id: str
    section_index: int
    question_index: int


@app.post("/api/regenerate")
def api_regenerate(req: RegenerateReq):
    api_key = _get_api_key()
    if not api_key:
        raise HTTPException(status_code=400, detail="API key is required.")
    history = _load_history()
    exam = next((e for e in history if e.get("id") == req.exam_id), None)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found in history.")

    try:
        sec = exam["sections"][req.section_index]
        existing = [q.get("question", "") for q in sec["questions"]]
        snippets = [q.get("source", "") for q in sec["questions"] if q.get("source")]
        new_q = regenerate_single_question(
            q_type=sec["type"],
            difficulty=exam.get("difficulty", "Difficult"),
            existing_questions=existing,
            context_snippets=snippets,
            api_key=api_key,
            model_name=_load_settings().get("model_name", ""),
            topic_filter=exam.get("topic_filter", ""),
        )
        sec["questions"][req.question_index] = new_q
        exam["metrics"] = compute_quality_metrics(exam)
        _export_all_formats(exam, exam["id"])
        _save_history(history)
        return exam
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/history")
def get_history():
    history = _load_history()
    return [
        {
            "id": e.get("id"),
            "title": e.get("title"),
            "difficulty": e.get("difficulty"),
            "total_marks": e.get("total_marks"),
            "created_at": e.get("created_at"),
            "source_files": e.get("source_files", []),
        }
        for e in history
    ]


@app.delete("/api/history")
def clear_history():
    _save_history([])
    return {"status": "cleared"}


@app.get("/api/history/{exam_id}")
def get_history_item(exam_id: str):
    history = _load_history()
    exam = next((e for e in history if e.get("id") == exam_id), None)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found.")
    return exam


@app.post("/api/chat")
async def api_chat(
    files: List[UploadFile] = File(...),
    question: str = Form(...),
    history: str = Form("[]"),
    groq_api_key: str = Form(""),
):
    api_key = groq_api_key.strip() or _get_api_key()
    if not api_key:
        raise HTTPException(status_code=400, detail="API key is required. Configure it in Settings.")
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one document to chat with.")

    try:
        chat_history = json.loads(history) if history else []
    except Exception:
        chat_history = []

    run_id = uuid.uuid4().hex[:8]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []
    for f_upload in files:
        ext = Path(f_upload.filename).suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported file: {f_upload.filename}.")
        dest = UPLOAD_DIR / f"chat_{run_id}_{Path(f_upload.filename).name}"
        with open(dest, "wb") as out:
            out.write(await f_upload.read())
        saved_paths.append(str(dest))

    model_name = os.environ.get("MODEL_NAME", "").strip() or _load_settings().get("model_name", "")
    try:
        return answer_document_question(
            doc_paths=saved_paths,
            question=question.strip(),
            chat_history=chat_history,
            api_key=api_key,
            model_name=model_name,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/mindmap")
async def api_mindmap(
    files: List[UploadFile] = File(...),
    topic_filter: str = Form(""),
    groq_api_key: str = Form(""),
):
    api_key = groq_api_key.strip() or _get_api_key()
    if not api_key:
        raise HTTPException(status_code=400, detail="API key is required. Configure it in Settings.")
    run_id = uuid.uuid4().hex[:8]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []
    for f_upload in files:
        ext = Path(f_upload.filename).suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported file: {f_upload.filename}.")
        dest = UPLOAD_DIR / f"mm_{run_id}_{Path(f_upload.filename).name}"
        with open(dest, "wb") as out:
            out.write(await f_upload.read())
        saved_paths.append(str(dest))
    model_name = os.environ.get("MODEL_NAME", "").strip() or _load_settings().get("model_name", "")
    try:
        return generate_mindmap(saved_paths, api_key=api_key, model_name=model_name, topic_filter=topic_filter)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/flashcards")
async def api_flashcards(
    files: List[UploadFile] = File(...),
    count: int = Form(10),
    topic_filter: str = Form(""),
    groq_api_key: str = Form(""),
):
    api_key = groq_api_key.strip() or _get_api_key()
    if not api_key:
        raise HTTPException(status_code=400, detail="API key is required. Configure it in Settings.")
    run_id = uuid.uuid4().hex[:8]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []
    for f_upload in files:
        ext = Path(f_upload.filename).suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported file: {f_upload.filename}.")
        dest = UPLOAD_DIR / f"fc_{run_id}_{Path(f_upload.filename).name}"
        with open(dest, "wb") as out:
            out.write(await f_upload.read())
        saved_paths.append(str(dest))
    model_name = os.environ.get("MODEL_NAME", "").strip() or _load_settings().get("model_name", "")
    try:
        return generate_flashcards(saved_paths, count=max(4, min(20, count)), api_key=api_key, model_name=model_name, topic_filter=topic_filter)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/preview-text")
async def preview_text(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail="Only PDF, PPTX, and DOCX files are supported.")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = UPLOAD_DIR / f"preview_{uuid.uuid4().hex[:8]}{ext}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())
    try:
        text = extract_document_text(str(tmp_path))
        return {"filename": file.filename, "text": text or "(No readable text found)"}
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/download/{filename}")
def download_pdf(filename: str):
    file_path = GENERATED_DIR / Path(filename).name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Generated file not found.")
    media = "application/vnd.openxmlformats-officedocument.wordprocessingml.document" if file_path.suffix == ".docx" else "application/pdf"
    return FileResponse(str(file_path), media_type=media, filename=file_path.name)
