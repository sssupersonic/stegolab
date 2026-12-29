from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parents[1]
FINAL_DOCX = ROOT / "docs" / "paper" / "基于LSB与DCT的图像信息隐藏及轻量深度学习检测研究与实现_论文模板终稿.docx"
CH06_MD = ROOT / "docs" / "paper" / "chapters" / "ch06_conclusion.md"
WORK_DOCX = Path(tempfile.gettempdir()) / "paper_work" / "ch06_summary_work.docx"


def insert_paragraph_after(paragraph: Paragraph, text: str = "", style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if style:
        new_para.style = style
    if text:
        new_para.add_run(text)
    return new_para


def remove_paragraph(paragraph: Paragraph) -> None:
    parent = paragraph._element.getparent()
    parent.remove(paragraph._element)
    paragraph._p = paragraph._element = None


def set_run_font(run, east_asia: str, ascii_font: str, size_pt: float, bold: bool = False) -> None:
    run.font.name = ascii_font
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), east_asia)
    r_fonts.set(qn("w:ascii"), ascii_font)
    r_fonts.set(qn("w:hAnsi"), ascii_font)


def format_runs(paragraph: Paragraph, east_asia: str, ascii_font: str, size_pt: float, bold: bool = False) -> None:
    for run in paragraph.runs:
        set_run_font(run, east_asia, ascii_font, size_pt, bold)


def set_paragraph_text(paragraph: Paragraph, text: str) -> None:
    for run in list(paragraph.runs):
        paragraph._p.remove(run._r)
    paragraph.add_run(text)


def format_heading1(paragraph: Paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.first_line_indent = Pt(0)
    format_runs(paragraph, "黑体", "Times New Roman", 16, True)


def format_body(paragraph: Paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.first_line_indent = Pt(24)
    format_runs(paragraph, "宋体", "Times New Roman", 12, False)


def find_index(doc: Document, candidates: set[str]) -> int:
    for index, paragraph in enumerate(doc.paragraphs):
        if paragraph.text.strip() in candidates:
            return index
    raise ValueError(f"Could not find any of: {sorted(candidates)}")


def load_summary_paragraphs() -> list[str]:
    paragraphs: list[str] = []
    for raw in CH06_MD.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        paragraphs.append(line.replace("`", ""))
    return paragraphs


def main() -> None:
    WORK_DOCX.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FINAL_DOCX, WORK_DOCX)
    doc = Document(WORK_DOCX)

    ch06_index = find_index(doc, {"6 总结与展望", "6 总结"})
    ack_index = find_index(doc, {"致谢"})
    ch06_heading = doc.paragraphs[ch06_index]
    set_paragraph_text(ch06_heading, "6 总结")
    ch06_heading.style = "Heading 1"
    format_heading1(ch06_heading)

    for paragraph in list(doc.paragraphs[ch06_index + 1:ack_index]):
        remove_paragraph(paragraph)

    previous = ch06_heading
    for text in load_summary_paragraphs():
        previous = insert_paragraph_after(previous, text, "论文正文")
        format_body(previous)

    page_break = insert_paragraph_after(previous)
    page_break.add_run().add_break(WD_BREAK.PAGE)

    doc.save(WORK_DOCX)
    print(WORK_DOCX)


if __name__ == "__main__":
    main()
