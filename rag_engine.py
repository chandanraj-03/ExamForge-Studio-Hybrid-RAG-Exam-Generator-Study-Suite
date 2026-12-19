import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import fitz  # PyMuPDF
import numpy as np
import requests
import textstat
from docx import Document
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pptx import Presentation
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger("rag_engine")
CACHE_DIR = Path(__file__).resolve().parent / "output" / "cache"

_EMBED_MODEL: Optional[SentenceTransformer] = None


def get_embedder() -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


def _extract_pptx_shape_text(shape) -> List[str]:
    texts: List[str] = []
    if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
        texts.append(shape.text_frame.text)
    if getattr(shape, "has_table", False):
        for row in shape.table.rows:
            texts.append(" | ".join(cell.text.strip() for cell in row.cells))
    if getattr(shape, "shapes", None):
        for sub in shape.shapes:
            texts.extend(_extract_pptx_shape_text(sub))
    return texts


def extract_document_text(file_path: str) -> str:
    path = Path(file_path)
    ext = path.suffix.lower()
    name = path.name
    try:
        if ext == ".pdf":
            doc = fitz.open(file_path)
            if doc.needs_pass:
                doc.close()
                raise ValueError(f"{name} is password-protected.")
            pages = [f"[{name} | Page {i}] {page.get_text('text')}" for i, page in enumerate(doc, 1) if page.get_text("text").strip()]
            doc.close()
            text = "\n".join(pages).strip()
            if not text:
                raise ValueError(f"No readable text found in {name}. If this is a scanned/image-only PDF, run OCR first.")
            return text
        if ext == ".pptx":
            prs = Presentation(file_path)
            parts: List[str] = []
            for idx, slide in enumerate(prs.slides, 1):
                slide_texts: List[str] = []
                for shape in slide.shapes:
                    slide_texts.extend(_extract_pptx_shape_text(shape))
                if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                    notes = slide.notes_slide.notes_text_frame.text.strip()
                    if notes:
                        slide_texts.append(f"[Notes] {notes}")
                if slide_texts:
                    parts.append(f"[{name} | Slide {idx}]\n" + "\n".join(t for t in slide_texts if t.strip()))
            text = "\n\n".join(parts).strip()
            if not text:
                raise ValueError(f"No readable text found in {name}.")
            return text
        if ext == ".docx":
            doc = Document(file_path)
            parts = [f"[{name}] " + p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    parts.append(" | ".join(cell.text.strip() for cell in row.cells))
            text = "\n".join(parts).strip()
            if not text:
                raise ValueError(f"No readable text found in {name}.")
            return text
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read {name}: {exc}") from exc
    raise ValueError(f"Unsupported file format: {ext}. Use PDF, PPTX, or DOCX.")


def extract_pdf_text(pdf_path: str) -> str:
    return extract_document_text(pdf_path)


def build_faiss_index(text: str, chunk_size: int = 800, chunk_overlap: int = 150):
    text_hash = hashlib.sha256(f"{chunk_size}:{chunk_overlap}:{text}".encode("utf-8")).hexdigest()[:16]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    idx_path = CACHE_DIR / f"{text_hash}.faiss"
    chunks_path = CACHE_DIR / f"{text_hash}.json"

    if idx_path.exists() and chunks_path.exists():
        logger.info("FAISS cache hit: %s", text_hash)
        index = faiss.read_index(str(idx_path))
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        return index, chunks

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    if not chunks:
        raise ValueError("No text could be extracted from the uploaded document(s).")

    embedder = get_embedder()
    embeddings = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    faiss.write_index(index, str(idx_path))
    chunks_path.write_text(json.dumps(chunks), encoding="utf-8")
    logger.info("FAISS index built & cached: %s (%d chunks)", text_hash, len(chunks))
    return index, chunks


def retrieve_context_chunks(query: str, index, chunks: List[str], top_k: int = 6) -> List[str]:
    if not chunks:
        return []
    embedder = get_embedder()
    k_cand = min(len(chunks), max(top_k * 3, 12))
    q_emb = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    _, dense_idx = index.search(q_emb, k_cand)
    dense_ranks = {int(idx): rank for rank, idx in enumerate(dense_idx[0]) if 0 <= idx < len(chunks)}

    # Sparse TF-IDF retrieval + Reciprocal Rank Fusion (RRF), with safe fallback if vocabulary is empty
    sparse_ranks: Dict[int, int] = {}
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        tfidf_matrix = vectorizer.fit_transform(chunks)
        q_tfidf = vectorizer.transform([query])
        sparse_scores = cosine_similarity(q_tfidf, tfidf_matrix).flatten()
        sparse_order = np.argsort(-sparse_scores)[:k_cand]
        sparse_ranks = {int(idx): rank for rank, idx in enumerate(sparse_order)}
    except ValueError:
        logger.warning("TF-IDF vocabulary empty; falling back to dense FAISS ranking.")

    rrf_scores: Dict[int, float] = {}
    for idx in set(dense_ranks) | set(sparse_ranks):
        r_d = dense_ranks.get(idx, k_cand + 10)
        r_s = sparse_ranks.get(idx, k_cand + 10)
        rrf_scores[idx] = (1.0 / (60.0 + r_d)) + (1.0 / (60.0 + r_s))

    ranked = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:k_cand]
    if len(ranked) <= top_k:
        return [chunks[i] for i in ranked]

    # Maximal Marginal Relevance (MMR) for chunk diversity
    cand_embs = embedder.encode([chunks[i] for i in ranked], convert_to_numpy=True, normalize_embeddings=True)
    selected_pos: List[int] = [0]
    remaining_pos = list(range(1, len(ranked)))
    lam = 0.7
    while len(selected_pos) < min(top_k, len(ranked)) and remaining_pos:
        best_pos = None
        best_mmr = -1e9
        for pos in remaining_pos:
            rel = float(np.dot(q_emb[0], cand_embs[pos]))
            red = max(float(np.dot(cand_embs[pos], cand_embs[s])) for s in selected_pos)
            mmr = lam * rel - (1.0 - lam) * red
            if mmr > best_mmr:
                best_mmr = mmr
                best_pos = pos
        selected_pos.append(best_pos)
        remaining_pos.remove(best_pos)

    return [chunks[ranked[p]] for p in selected_pos]


def retrieve_context(query: str, index, chunks: List[str], top_k: int = 6) -> str:
    return "\n\n---\n\n".join(retrieve_context_chunks(query, index, chunks, top_k=top_k))


BLOOM_MAP = {
    "Normal": "Remembering & Understanding (definitions, basic concepts, direct recall)",
    "Difficult": "Applying & Analyzing (problem solving, comparisons, cause-and-effect)",
    "Nightmare": "Evaluating & Creating (critical synthesis, edge cases, multi-concept reasoning)",
}

DEFAULT_MARKS_MAP = {
    "MCQ": 1,
    "True/False": 1,
    "Fill in the Blanks": 1,
    "Short Answer": 5,
    "Descriptive": 10,
}


def _answer_format_instruction(q_type: str) -> str:
    if q_type == "Descriptive":
        return (
            'For "Descriptive" questions, the "answer" MUST be a detailed explanation formatted as '
            '5 to 7 bullet points separated by \\n (each starting with "- ") and MUST include a concrete example. '
            'Escape all newlines inside JSON strings as \\n.'
        )
    if q_type == "True/False":
        return 'For "True/False", include True/False and a brief justification in "answer".'
    return 'Provide the exact, concise correct answer in "answer".'


def _parse_questions_json(content: str) -> List[Dict]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned, strict=False)
        if isinstance(data, list):
            return _normalize_question_items(data)
        if isinstance(data, dict):
            for val in data.values():
                if isinstance(val, list):
                    return _normalize_question_items(val)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[.*", cleaned, re.DOTALL)
    if match:
        fragment = match.group(0)
        try:
            data = json.loads(fragment, strict=False)
            if isinstance(data, list):
                return _normalize_question_items(data)
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder(strict=False)
        items: List[Dict] = []
        idx = fragment.find("{")
        while idx != -1 and idx < len(fragment):
            try:
                obj, end_idx = decoder.raw_decode(fragment, idx)
                if isinstance(obj, dict) and "question" in obj:
                    items.append(obj)
                idx = fragment.find("{", end_idx)
            except json.JSONDecodeError:
                idx = fragment.find("{", idx + 1)
        if items:
            return _normalize_question_items(items)
    return []


def _normalize_question_items(items: List[Dict]) -> List[Dict]:
    normalized: List[Dict] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        q_text = str(raw.get("question", "")).strip()
        if not q_text:
            continue
        opts = raw.get("options") or []
        if not isinstance(opts, list):
            opts = []
        opts = [str(o).strip() for o in opts if str(o).strip()]
        ans = raw.get("answer", "")
        if isinstance(ans, list):
            ans = "\n".join(str(x) for x in ans)
        else:
            ans = str(ans).strip()
        normalized.append({"question": q_text, "options": opts, "answer": ans})
    return normalized


def _call_llm(prompt: str, api_key: str, model_name: Optional[str] = None, max_retries: int = 3) -> str:
    is_xai = api_key.startswith("xai-")
    is_openrouter = api_key.startswith("sk-or-")
    chosen_model = (model_name or "").strip()

    for attempt in range(max_retries):
        try:
            if is_xai or is_openrouter:
                url = "https://openrouter.ai/api/v1/chat/completions" if is_openrouter else "https://api.x.ai/v1/chat/completions"
                if not chosen_model:
                    chosen_model = "meta-llama/llama-3.3-70b-instruct" if is_openrouter else "grok-3-mini"
                resp = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": chosen_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.4,
                        "max_tokens": 4096,
                    },
                    timeout=120,
                )
                if resp.status_code in {429, 502, 503, 504} and attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                if not resp.ok:
                    provider = "OpenRouter" if is_openrouter else "xAI"
                    raise RuntimeError(f"{provider} API error {resp.status_code}: {resp.text}")
                msg = resp.json()["choices"][0]["message"]
                return (msg.get("content") or msg.get("reasoning") or "").strip()

            client = Groq(api_key=api_key)
            completion = client.chat.completions.create(
                model=chosen_model or "llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_tokens=4096,
            )
            return (completion.choices[0].message.content or "").strip()
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt < max_retries - 1:
                logger.warning("Transient LLM error (attempt %d): %s", attempt + 1, exc)
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"LLM request failed after {max_retries} attempts: {exc}") from exc
    raise RuntimeError("LLM request failed.")


def _deduplicate_questions(items: List[Dict], threshold: float = 0.88) -> List[Dict]:
    if len(items) <= 1:
        return items
    embedder = get_embedder()
    texts = [q.get("question", "") for q in items]
    embs = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    kept: List[Dict] = []
    kept_embs: List[np.ndarray] = []
    for item, emb in zip(items, embs):
        if not any(float(np.dot(emb, prev)) >= threshold for prev in kept_embs):
            kept.append(item)
            kept_embs.append(emb)
    return kept


def _attach_sources(items: List[Dict], chunks: List[str]) -> List[Dict]:
    if not items or not chunks:
        return items
    embedder = get_embedder()
    qa_texts = [f"{q.get('question', '')} {q.get('answer', '')}" for q in items]
    q_embs = embedder.encode(qa_texts, convert_to_numpy=True, normalize_embeddings=True)
    c_embs = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    sims = np.matmul(q_embs, c_embs.T)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    for idx, item in enumerate(items):
        best_c = int(np.argmax(sims[idx]))
        sem_sim = max(0.0, float(sims[idx][best_c]))
        rouge_l = scorer.score(chunks[best_c], qa_texts[idx])["rougeL"].fmeasure
        grounding = round(min(100.0, (0.75 * sem_sim + 0.25 * rouge_l) * 100.0), 1)
        snippet = chunks[best_c].replace("\n", " ").strip()
        item["source"] = snippet[:220] + ("..." if len(snippet) > 220 else "")
        item["grounding_score"] = grounding
    return items


def compute_quality_metrics(exam_data: Dict) -> Dict:
    all_items = [q for sec in exam_data.get("sections", []) for q in sec.get("questions", [])]
    all_q = [q.get("question", "") for q in all_items]
    joined = " ".join(all_q).strip()
    readability = round(textstat.flesch_reading_ease(joined), 1) if len(joined.split()) >= 5 else 0.0
    avg_words = round(sum(len(q.split()) for q in all_q) / len(all_q), 1) if all_q else 0.0

    grounding_vals = [float(q["grounding_score"]) for q in all_items if "grounding_score" in q]
    avg_grounding = round(sum(grounding_vals) / len(grounding_vals), 1) if grounding_vals else 0.0

    diversity = 100.0
    if len(all_q) > 1:
        embs = get_embedder().encode(all_q, convert_to_numpy=True, normalize_embeddings=True)
        sim_mat = np.matmul(embs, embs.T)
        upper = sim_mat[np.triu_indices(len(all_q), k=1)]
        diversity = round(max(0.0, (1.0 - float(np.mean(upper))) * 100.0), 1)

    return {
        "total_questions": len(all_q),
        "readability_flesch": readability,
        "avg_question_words": avg_words,
        "avg_grounding_pct": avg_grounding,
        "diversity_pct": diversity,
        "retrieval_mode": "Hybrid (FAISS + TF-IDF RRF + MMR)",
        "bloom_focus": BLOOM_MAP.get(exam_data.get("difficulty", "Difficult"), ""),
    }


def generate_exam_paper(
    pdf_paths: List[str],
    difficulty: str,
    question_types: List[str],
    questions_per_type: int,
    groq_api_key: str,
    model_name: str = "",
    exam_title: str = "AI-Generated Examination Paper",
    topic_filter: str = "",
    institution: str = "",
    course_code: str = "",
    duration: str = "2 Hours",
    custom_marks: Optional[Dict[str, int]] = None,
) -> Dict:
    if not groq_api_key:
        raise ValueError("API key is required.")

    raw_texts = [extract_document_text(p) for p in pdf_paths]
    combined_text = "\n\n".join(t for t in raw_texts if t)
    index, chunks = build_faiss_index(combined_text)

    bloom_desc = BLOOM_MAP.get(difficulty, BLOOM_MAP["Difficult"])
    marks_map = {**DEFAULT_MARKS_MAP, **(custom_marks or {})}
    sections = []
    total_marks = 0
    topic_clause = f"Focus specifically on these topics/chapters: {topic_filter}." if topic_filter.strip() else ""

    for q_type in question_types:
        marks_each = int(marks_map.get(q_type, 2))
        if questions_per_type <= 0:
            target_count = max(5, min(20, round(len(chunks) / max(2, len(question_types) * 2))))
        else:
            target_count = questions_per_type

        answer_rule = _answer_format_instruction(q_type)
        batch_size = 4 if q_type == "Descriptive" else 5
        num_batches = max(1, (target_count + batch_size - 1) // batch_size)
        seg_size = max(1, len(chunks) // num_batches)

        items: List[Dict] = []
        used_context_chunks: List[str] = []
        remaining = target_count

        for b_idx in range(num_batches):
            if remaining <= 0:
                break
            ask_n = min(batch_size, remaining)
            seg_start = b_idx * seg_size
            seg_end = len(chunks) if b_idx == num_batches - 1 else min(len(chunks), (b_idx + 1) * seg_size)
            seg_chunks = chunks[seg_start:seg_end] or chunks

            # Sample evenly across this document segment + hybrid retrieval when topic filter is set
            step = max(1, len(seg_chunks) // min(len(seg_chunks), max(6, ask_n * 2)))
            seg_sampled = [seg_chunks[i] for i in range(0, len(seg_chunks), step)][: max(6, ask_n * 2)]
            if topic_filter.strip():
                query = f"{topic_filter} Key concepts for {q_type} at {difficulty} level"
                hybrid = retrieve_context_chunks(query, index, chunks, top_k=3)
                batch_ctx_chunks = list(dict.fromkeys(seg_sampled + hybrid))
            else:
                batch_ctx_chunks = seg_sampled

            used_context_chunks.extend(batch_ctx_chunks)
            context = "\n\n---\n\n".join(batch_ctx_chunks)
            avoid_list = "\n".join(f"- {q.get('question', '')}" for q in items)
            avoid_clause = f"\nDo NOT repeat these already generated questions:\n{avoid_list}" if avoid_list else ""
            prompt = f"""You are an expert university examiner.
Using ONLY the provided study material context (covering document segment {b_idx + 1} of {num_batches}), generate {ask_n} unique {q_type} questions.
Difficulty level: {difficulty} — Bloom's Taxonomy focus: {bloom_desc}.
{topic_clause}{avoid_clause}
Marks per question: {marks_each}.

Return STRICTLY a valid JSON array of objects, with no markdown fences or extra text.
Each object must have:
- "question": string (for Fill in the Blanks, use "_____" for the blank)
- "options": array of 4 strings (ONLY for "MCQ", otherwise [])
- "answer": string ({answer_rule})

Context:
{context}
"""
            content = _call_llm(prompt, groq_api_key, model_name=model_name)
            batch_items = _parse_questions_json(content)
            if not batch_items and not items:
                raise RuntimeError(f"Failed to parse questions for '{q_type}'. Raw model output: {content[:300] or '(empty)'}")
            items.extend(batch_items)
            remaining -= ask_n

        items = _deduplicate_questions(items)
        items = _attach_sources(items, list(dict.fromkeys(used_context_chunks)))
        section_marks = len(items) * marks_each
        total_marks += section_marks
        sections.append(
            {
                "type": q_type,
                "marks_each": marks_each,
                "section_marks": section_marks,
                "questions": items,
            }
        )

    exam_data = {
        "title": exam_title,
        "institution": institution,
        "course_code": course_code,
        "duration": duration,
        "topic_filter": topic_filter,
        "difficulty": difficulty,
        "total_marks": total_marks,
        "chunks_indexed": len(chunks),
        "source_files": [Path(p).name for p in pdf_paths],
        "sections": sections,
    }
    exam_data["metrics"] = compute_quality_metrics(exam_data)
    return exam_data


def regenerate_single_question(
    q_type: str,
    difficulty: str,
    existing_questions: List[str],
    context_snippets: List[str],
    api_key: str,
    model_name: str = "",
    topic_filter: str = "",
) -> Dict:
    bloom_desc = BLOOM_MAP.get(difficulty, BLOOM_MAP["Difficult"])
    context = "\n\n---\n\n".join(context_snippets) if context_snippets else "General course concepts."
    avoid = "\n".join(f"- {q}" for q in existing_questions[:10])
    answer_rule = _answer_format_instruction(q_type)
    prompt = f"""You are an expert university examiner.
Generate ONE new {q_type} question at {difficulty} level ({bloom_desc}).
{f'Topic focus: {topic_filter}.' if topic_filter else ''}
Do NOT repeat any of these existing questions:
{avoid}

Return STRICTLY a valid JSON array with 1 object containing "question", "options" (4 strings for MCQ else []), and "answer" ({answer_rule}).

Context:
{context}
"""
    content = _call_llm(prompt, api_key, model_name=model_name)
    items = _parse_questions_json(content)
    if not items:
        raise RuntimeError(f"Failed to regenerate question. Raw output: {content[:250]}")
    item = items[0]
    if context_snippets:
        item["source"] = context_snippets[0][:220]
    return item


def answer_document_question(
    doc_paths: List[str],
    question: str,
    chat_history: List[Dict[str, str]],
    api_key: str,
    model_name: str = "",
) -> Dict:
    if not api_key:
        raise ValueError("API key is required.")
    raw_texts = [extract_document_text(p) for p in doc_paths]
    combined_text = "\n\n".join(t for t in raw_texts if t)
    index, chunks = build_faiss_index(combined_text)

    # Multi-query decomposition for comparative questions (e.g. "difference between X and Y", "X vs Y")
    sub_queries = [question]
    comp_match = re.search(
        r"(?:difference\s+between|compare|contrast)\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)(?:\?|$)",
        question,
        re.IGNORECASE,
    ) or re.search(r"(.+?)\s+(?:vs\.?|versus)\s+(.+?)(?:\?|$)", question, re.IGNORECASE)
    if comp_match:
        sub_queries.extend([comp_match.group(1).strip(), comp_match.group(2).strip()])

    seen_chunks = set()
    context_chunks: List[str] = []
    per_k = 4 if len(sub_queries) > 1 else 7
    for sq in sub_queries:
        for ch in retrieve_context_chunks(sq, index, chunks, top_k=per_k):
            if ch not in seen_chunks:
                seen_chunks.add(ch)
                context_chunks.append(ch)
    context_chunks = context_chunks[:10]
    context = "\n\n---\n\n".join(context_chunks)
    history_text = "\n".join(f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}" for m in chat_history[-6:])

    prompt = f"""You are a helpful academic tutor. Answer the user's question using ONLY the provided study material context.
If the question compares or asks for differences between concepts that are discussed separately in different sections of the document, synthesize a clear comparison (e.g., bullet points or a side-by-side summary) from the retrieved sections.
Only say information is not in the document if a concept is genuinely absent from the context. Cite page/slide numbers when visible.

{f'Recent Conversation:{chr(10)}{history_text}{chr(10)}' if history_text else ''}
Context:
{context}

Question: {question}
Answer:"""
    answer = _call_llm(prompt, api_key, model_name=model_name)
    sources = [c.replace("\n", " ").strip()[:180] + ("..." if len(c) > 180 else "") for c in context_chunks[:3]]
    return {"answer": answer, "sources": sources}


def generate_mindmap(doc_paths: List[str], api_key: str, model_name: str = "", topic_filter: str = "") -> Dict:
    if not api_key:
        raise ValueError("API key is required.")
    raw_texts = [extract_document_text(p) for p in doc_paths]
    combined_text = "\n\n".join(t for t in raw_texts if t)
    index, chunks = build_faiss_index(combined_text)

    step = max(1, len(chunks) // min(len(chunks), 12))
    sampled = [chunks[i] for i in range(0, len(chunks), step)][:12]
    if topic_filter.strip():
        sampled = list(dict.fromkeys(retrieve_context_chunks(topic_filter, index, chunks, top_k=5) + sampled))
    context = "\n\n---\n\n".join(sampled)

    prompt = f"""Create a comprehensive Mermaid mindmap summarizing the study material.
{f'Focus on: {topic_filter}.' if topic_filter.strip() else ''}
Rules:
1. Start strictly with: mindmap
2. Second line:   root((Main Topic))
3. Use 2-space indentation for branches (4 to 6 main branches, 2 to 4 sub-nodes each).
4. Keep node labels short (2-6 words), NO special characters like quotes, colons, parentheses, or brackets inside child node text.
5. Return ONLY the Mermaid mindmap code, no markdown fences or explanation.

Context:
{context}
"""
    raw = _call_llm(prompt, api_key, model_name=model_name)
    cleaned = re.sub(r"^```(?:mermaid)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
    if not cleaned.startswith("mindmap"):
        idx = cleaned.find("mindmap")
        cleaned = cleaned[idx:] if idx != -1 else "mindmap\n  root((Study Material))\n    Overview\n      Key Concepts"
    return {"mermaid": cleaned, "chunks_used": len(sampled)}


def generate_flashcards(
    doc_paths: List[str],
    count: int,
    api_key: str,
    model_name: str = "",
    topic_filter: str = "",
) -> Dict:
    if not api_key:
        raise ValueError("API key is required.")
    raw_texts = [extract_document_text(p) for p in doc_paths]
    combined_text = "\n\n".join(t for t in raw_texts if t)
    index, chunks = build_faiss_index(combined_text)

    step = max(1, len(chunks) // min(len(chunks), 14))
    sampled = [chunks[i] for i in range(0, len(chunks), step)][:14]
    if topic_filter.strip():
        sampled = list(dict.fromkeys(retrieve_context_chunks(topic_filter, index, chunks, top_k=5) + sampled))
    context = "\n\n---\n\n".join(sampled)

    prompt = f"""Generate {count} high-yield study flashcards covering the provided study material.
{f'Focus on: {topic_filter}.' if topic_filter.strip() else ''}
Return STRICTLY a valid JSON array of objects, with no markdown fences or extra text.
Each object must have:
- "topic": short topic tag (2-4 words)
- "front": concise question or term
- "back": clear, memorable answer or explanation (1-3 sentences)

Context:
{context}
"""
    raw = _call_llm(prompt, api_key, model_name=model_name)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
    cards: List[Dict] = []
    try:
        data = json.loads(cleaned, strict=False)
        if isinstance(data, list):
            cards = data
        elif isinstance(data, dict):
            for v in data.values():
                if isinstance(v, list):
                    cards = v
                    break
    except json.JSONDecodeError:
        match = re.search(r"\[.*", cleaned, re.DOTALL)
        if match:
            dec = json.JSONDecoder(strict=False)
            idx = match.group(0).find("{")
            while idx != -1 and idx < len(match.group(0)):
                try:
                    obj, end_idx = dec.raw_decode(match.group(0), idx)
                    if isinstance(obj, dict) and "front" in obj:
                        cards.append(obj)
                    idx = match.group(0).find("{", end_idx)
                except json.JSONDecodeError:
                    idx = match.group(0).find("{", idx + 1)
    if not cards:
        raise RuntimeError(f"Failed to parse flashcards. Raw output: {raw[:250]}")
    return {"cards": cards}
