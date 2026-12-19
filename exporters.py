from pathlib import Path
from typing import Dict

from docx import Document
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def export_exam_pdf(exam_data: Dict, output_path: str, include_answers: bool = True) -> str:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(output_path, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    inst_style = ParagraphStyle("Inst", parent=styles["Normal"], fontSize=11, spaceAfter=2, textColor=colors.HexColor("#334155"), alignment=1)
    title_style = ParagraphStyle("ExamTitle", parent=styles["Title"], fontSize=18, spaceAfter=6, textColor=colors.HexColor("#1e293b"))
    meta_style = ParagraphStyle("ExamMeta", parent=styles["Normal"], fontSize=10, spaceAfter=14, textColor=colors.HexColor("#475569"), alignment=1)
    sec_style = ParagraphStyle("SecHeader", parent=styles["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#0f172a"))
    q_style = ParagraphStyle("Question", parent=styles["Normal"], fontSize=10.5, spaceAfter=4, leading=14)
    opt_style = ParagraphStyle("Option", parent=styles["Normal"], fontSize=10, leftIndent=18, spaceAfter=2)

    story = []
    if exam_data.get("institution"):
        story.append(Paragraph(f"<b>{exam_data['institution']}</b>", inst_style))
    story.append(Paragraph(exam_data.get("title", "Examination Paper"), title_style))

    meta_parts = []
    if exam_data.get("course_code"):
        meta_parts.append(f"Course: <b>{exam_data['course_code']}</b>")
    if exam_data.get("duration"):
        meta_parts.append(f"Duration: <b>{exam_data['duration']}</b>")
    meta_parts.append(f"Difficulty: <b>{exam_data.get('difficulty', 'Normal')}</b>")
    meta_parts.append(f"Total Marks: <b>{exam_data.get('total_marks', 0)}</b>")
    story.append(Paragraph(" &nbsp;|&nbsp; ".join(meta_parts), meta_style))

    for s_idx, sec in enumerate(exam_data.get("sections", []), 1):
        story.append(
            Paragraph(
                f"Section {s_idx}: {sec['type']} ({sec['section_marks']} Marks — {sec['marks_each']} mark(s) each)",
                sec_style,
            )
        )
        for q_idx, q in enumerate(sec.get("questions", []), 1):
            story.append(Paragraph(f"<b>Q{q_idx}.</b> {q.get('question', '')}", q_style))
            for o_idx, opt in enumerate(q.get("options") or []):
                label = chr(65 + o_idx)
                story.append(Paragraph(f"{label}) {opt}", opt_style))
            story.append(Spacer(1, 6))

    if include_answers:
        story.append(Spacer(1, 14))
        story.append(Paragraph("Answer Key", sec_style))
        for s_idx, sec in enumerate(exam_data.get("sections", []), 1):
            story.append(Paragraph(f"<b>Section {s_idx}: {sec['type']}</b>", q_style))
            for q_idx, q in enumerate(sec.get("questions", []), 1):
                ans_html = str(q.get("answer", "")).replace("\n", "<br/>")
                story.append(Paragraph(f"<b>Q{q_idx}:</b><br/>{ans_html}", opt_style))
            story.append(Spacer(1, 6))

    doc.build(story)
    return output_path


def export_exam_docx(exam_data: Dict, output_path: str) -> str:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    if exam_data.get("institution"):
        p = doc.add_paragraph(exam_data["institution"])
        p.alignment = 1
    doc.add_heading(exam_data.get("title", "Examination Paper"), level=0)
    meta = f"Course: {exam_data.get('course_code', '-')} | Duration: {exam_data.get('duration', '-')} | Difficulty: {exam_data.get('difficulty', 'Normal')} | Total Marks: {exam_data.get('total_marks', 0)}"
    doc.add_paragraph(meta)

    for s_idx, sec in enumerate(exam_data.get("sections", []), 1):
        doc.add_heading(f"Section {s_idx}: {sec['type']} ({sec['section_marks']} Marks)", level=1)
        for q_idx, q in enumerate(sec.get("questions", []), 1):
            doc.add_paragraph(f"Q{q_idx}. {q.get('question', '')}")
            for o_idx, opt in enumerate(q.get("options") or []):
                doc.add_paragraph(f"    {chr(65 + o_idx)}) {opt}")

    doc.add_heading("Answer Key", level=1)
    for s_idx, sec in enumerate(exam_data.get("sections", []), 1):
        doc.add_heading(f"Section {s_idx}: {sec['type']}", level=2)
        for q_idx, q in enumerate(sec.get("questions", []), 1):
            doc.add_paragraph(f"Q{q_idx}: {q.get('answer', '')}")

    doc.save(output_path)
    return output_path
