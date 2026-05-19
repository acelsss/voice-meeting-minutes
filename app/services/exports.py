from pathlib import Path
from typing import Iterable, Optional

from app.models import ProcessResult, TranscriptSegment
from app.services.db import safe_filename


def build_minutes_markdown(result: ProcessResult) -> str:
    return result.meeting_minutes.strip() + "\n"


def build_transcript_text(result: ProcessResult) -> str:
    return result.transcript_text.strip() + "\n"


def create_docx_export(result: ProcessResult, output_path: Path) -> Path:
    try:
        from docx import Document
        from docx.enum.text import WD_BREAK
        from docx.oxml.ns import qn
        from docx.shared import Pt
    except ImportError as exc:
        raise RuntimeError("未安装 python-docx，无法生成 Word 文件。") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    styles["Normal"].font.size = Pt(10.5)

    title = doc.add_heading("会议纪要", level=0)
    title.runs[0].font.name = "Arial"
    title.runs[0]._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    doc.add_paragraph(f"音频文件：{result.filename}")
    doc.add_paragraph(f"ASR 模型：{result.metadata.get('asr_provider', '')} / {result.metadata.get('asr_model', '')}")
    doc.add_paragraph(f"纪要模型：{result.metadata.get('llm_provider', '')} / {result.metadata.get('llm_model', '')}")

    if result.warnings:
        doc.add_heading("处理提醒", level=1)
        for warning in result.warnings:
            doc.add_paragraph(warning, style="List Bullet")

    doc.add_heading("结构化纪要", level=1)
    _add_markdown_like_content(doc, result.meeting_minutes)

    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.add_heading("逐字稿", level=1)
    for segment in result.transcript_segments:
        _add_transcript_segment(doc, segment)

    doc.save(output_path)
    return output_path


def export_basename(filename: str) -> str:
    stem = Path(filename).stem
    return f"{safe_filename(stem)}-会议纪要"


def _add_markdown_like_content(doc, markdown: str) -> None:
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line or line == "---":
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif line.startswith("- ") or line.startswith("* "):
            doc.add_paragraph(_strip_markdown(line[2:].strip()), style="List Bullet")
        elif _looks_numbered(line):
            doc.add_paragraph(_strip_markdown(line), style="List Number")
        else:
            doc.add_paragraph(_strip_markdown(line))


def _add_transcript_segment(doc, segment: TranscriptSegment) -> None:
    prefix = segment.speaker
    if segment.start is not None and segment.end is not None:
        prefix = f"{prefix} [{_fmt_time(segment.start)}-{_fmt_time(segment.end)}]"
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(f"{prefix}：")
    run.bold = True
    paragraph.add_run(segment.text)


def _strip_markdown(text: str) -> str:
    return text.replace("**", "").replace("__", "").strip()


def _looks_numbered(text: str) -> bool:
    first = text.split(" ", 1)[0]
    return len(first) > 1 and first[:-1].isdigit() and first[-1] in {".", "、"}


def _fmt_time(seconds: float) -> str:
    total = int(seconds)
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
