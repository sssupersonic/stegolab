from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parents[1]
FINAL_DOCX = ROOT / "docs" / "paper" / "基于LSB与DCT的图像信息隐藏及轻量深度学习检测研究与实现_论文模板终稿.docx"
WORK_DOCX = Path(tempfile.gettempdir()) / "paper_work" / "final_user_fixes_work.docx"
REFERENCES_MD = ROOT / "docs" / "paper" / "chapters" / "ch07_references.md"
APPENDIX_MD = ROOT / "docs" / "paper" / "chapters" / "ch09_appendix.md"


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


def has_page_break(paragraph: Paragraph) -> bool:
    return 'w:type="page"' in paragraph._p.xml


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


def format_paragraph_runs(paragraph: Paragraph, east_asia: str, ascii_font: str, size_pt: float, bold: bool = False) -> None:
    for run in paragraph.runs:
        set_run_font(run, east_asia, ascii_font, size_pt, bold)


def format_major_heading(paragraph: Paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.first_line_indent = Pt(0)
    format_paragraph_runs(paragraph, "黑体", "Times New Roman", 16, True)


def format_reference_paragraph(paragraph: Paragraph) -> None:
    indent_twips = str(round(11 / 25.4 * 1440))
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.left_indent = Mm(11)
    paragraph.paragraph_format.first_line_indent = None
    paragraph.paragraph_format.tab_stops.clear_all()
    paragraph.paragraph_format.tab_stops.add_tab_stop(Mm(11))
    p_pr = paragraph._p.get_or_add_pPr()
    ind = p_pr.ind
    if ind is None:
        ind = OxmlElement("w:ind")
        p_pr.append(ind)
    for attr in ("w:firstLine", "w:firstLineChars", "w:hangingChars"):
        if ind.get(qn(attr)) is not None:
            del ind.attrib[qn(attr)]
    ind.set(qn("w:left"), indent_twips)
    ind.set(qn("w:hanging"), indent_twips)
    format_paragraph_runs(paragraph, "宋体", "Times New Roman", 12, False)


def format_body_paragraph(paragraph: Paragraph, first_line: bool = True, align=WD_ALIGN_PARAGRAPH.LEFT) -> None:
    paragraph.alignment = align
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.first_line_indent = Pt(24) if first_line else Pt(0)
    format_paragraph_runs(paragraph, "宋体", "Times New Roman", 12, False)


def format_appendix_label(paragraph: Paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.first_line_indent = Pt(0)
    format_paragraph_runs(paragraph, "黑体", "Times New Roman", 12, False)


def format_appendix_title(paragraph: Paragraph, east_asia: str = "黑体", ascii_font: str = "Times New Roman", size_pt: float = 16) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.first_line_indent = Pt(0)
    format_paragraph_runs(paragraph, east_asia, ascii_font, size_pt, True)


def find_paragraph(doc: Document, text: str) -> Paragraph:
    for paragraph in doc.paragraphs:
        if paragraph.text.strip() == text:
            return paragraph
    raise ValueError(f"Paragraph not found: {text}")


def find_paragraph_index(doc: Document, text: str) -> int:
    for index, paragraph in enumerate(doc.paragraphs):
        if paragraph.text.strip() == text:
            return index
    raise ValueError(f"Paragraph not found: {text}")


def parse_references() -> list[str]:
    refs: list[str] = []
    for line in REFERENCES_MD.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^(?:\[(\d+)\]|(\d+)\.)\s*(.+)$", line)
        if match:
            number = match.group(1) or match.group(2)
            refs.append(f"[{number}]\t{match.group(3)}")
    return refs


def parse_appendix() -> dict[str, list[str] | str]:
    lines = APPENDIX_MD.read_text(encoding="utf-8").splitlines()
    subtitle = ""
    english_title = ""
    english_source = ""
    chinese_label = "中文译文 A"
    chinese_title = ""
    chinese_source = ""
    english_paras: list[str] = []
    chinese_paras: list[str] = []
    mode = "none"
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line == "# 附    录":
            continue
        if line.startswith("## 附录 A"):
            subtitle = line[3:].strip()
            mode = "english"
            continue
        if line.startswith("### ") and mode == "english" and not english_title:
            english_title = line[4:].strip()
            continue
        if line.startswith("资料来源") and mode == "english" and not english_source:
            english_source = line
            continue
        if line.startswith("## 中文译文"):
            chinese_label = line[3:].strip()
            mode = "chinese"
            continue
        if line.startswith("### ") and mode == "chinese" and not chinese_title:
            chinese_title = line[4:].strip()
            continue
        if line.startswith("资料来源") and mode == "chinese" and not chinese_source:
            chinese_source = line
            continue
        if mode == "english":
            english_paras.append(line)
        elif mode == "chinese":
            chinese_paras.append(line)
    return {
        "subtitle": subtitle,
        "english_title": english_title,
        "english_source": english_source,
        "english_paras": english_paras,
        "chinese_label": chinese_label,
        "chinese_title": chinese_title,
        "chinese_source": chinese_source,
        "chinese_paras": chinese_paras,
    }


def remove_duplicate_page_break_before_ack(doc: Document) -> None:
    ack_index = find_paragraph_index(doc, "致谢")
    previous_breaks: list[Paragraph] = []
    index = ack_index - 1
    while index >= 0:
        paragraph = doc.paragraphs[index]
        if paragraph.text.strip() == "" and has_page_break(paragraph):
            previous_breaks.append(paragraph)
            index -= 1
            continue
        if paragraph.text.strip() == "":
            index -= 1
            continue
        break
    # Keep one page break before the acknowledgements heading; remove extras only.
    for paragraph in previous_breaks[1:]:
        remove_paragraph(paragraph)


def replace_references(doc: Document) -> None:
    refs = parse_references()
    ref_heading = find_paragraph(doc, "参考文献")
    appendix_heading = find_paragraph(doc, "附    录")
    format_major_heading(ref_heading)

    start = find_paragraph_index(doc, "参考文献")
    end = find_paragraph_index(doc, "附    录")
    for paragraph in list(doc.paragraphs[start + 1:end]):
        remove_paragraph(paragraph)

    prev = ref_heading
    for ref in refs:
        prev = insert_paragraph_after(prev, ref, "Normal")
        format_reference_paragraph(prev)
    page_break_para = insert_paragraph_after(prev)
    page_break_para.add_run().add_break(WD_BREAK.PAGE)


def replace_appendix(doc: Document) -> None:
    data = parse_appendix()
    appendix_heading = find_paragraph(doc, "附    录")
    format_major_heading(appendix_heading)

    start = find_paragraph_index(doc, "附    录")
    for paragraph in list(doc.paragraphs[start + 1:]):
        remove_paragraph(paragraph)

    prev = appendix_heading
    prev = insert_paragraph_after(prev, str(data["subtitle"]))
    format_appendix_label(prev)

    prev = insert_paragraph_after(prev, str(data["english_title"]))
    format_appendix_title(prev, "黑体", "Times New Roman", 12)

    prev = insert_paragraph_after(prev, str(data["english_source"]))
    format_body_paragraph(prev, first_line=False)

    for text in data["english_paras"]:
        prev = insert_paragraph_after(prev, str(text), "论文正文")
        format_body_paragraph(prev, first_line=True)

    prev = insert_paragraph_after(prev)
    prev = insert_paragraph_after(prev, str(data["chinese_label"]))
    format_appendix_label(prev)

    prev = insert_paragraph_after(prev, str(data["chinese_title"]))
    format_appendix_title(prev, "黑体", "Times New Roman", 16)

    prev = insert_paragraph_after(prev, str(data["chinese_source"]))
    format_body_paragraph(prev, first_line=False)

    for text in data["chinese_paras"]:
        prev = insert_paragraph_after(prev, str(text), "论文正文")
        format_body_paragraph(prev, first_line=True)


def main() -> None:
    WORK_DOCX.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FINAL_DOCX, WORK_DOCX)
    doc = Document(WORK_DOCX)
    remove_duplicate_page_break_before_ack(doc)
    replace_references(doc)
    replace_appendix(doc)
    doc.save(WORK_DOCX)
    print(WORK_DOCX)


if __name__ == "__main__":
    main()
