from __future__ import annotations

from argparse import ArgumentParser
from datetime import date, datetime
from pathlib import Path
import json
import re
from zipfile import ZipFile

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT, WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


DEFAULT_TITLE = "基于LSB与DCT的图像信息隐藏及轻量深度学习检测研究与实现"
DEFAULT_ENGLISH_TITLE = (
    "Research and Implementation of Image Information Hiding and "
    "Lightweight Deep Learning Detection Based on LSB and DCT"
)
DEFAULT_OUTPUT_NAME = "基于LSB与DCT的图像信息隐藏及轻量深度学习检测研究与实现_论文模板终稿.docx"
DEFAULT_METADATA_NAME = "paper_metadata.json"
DEFAULT_ABSTRACT_ZH_NAME = "abstract_zh.md"
DEFAULT_ABSTRACT_EN_NAME = "abstract_en.md"
HEADER_TEXT = "东北大学秦皇岛分校本科生毕业设计（论文）"

DEFAULT_METADATA = {
    "school_name": "东北大学秦皇岛分校",
    "thesis_type": "本科毕业设计（论文）",
    "title": DEFAULT_TITLE,
    "english_title": DEFAULT_ENGLISH_TITLE,
    "author": "待补充",
    "class_name": "待补充",
    "student_id": "待补充",
    "major": "待补充",
    "college": "计算机与通信工程学院",
    "advisor": "待补充",
    "date": "",
    "keywords_zh": ["图像隐写", "LSB", "DCT", "图像隐写分析", "轻量CNN"],
    "keywords_en": ["image steganography", "LSB", "DCT", "steganalysis", "lightweight CNN"],
}

DEFAULT_ABSTRACT_ZH = (
    "本文围绕基于LSB与DCT的图像信息隐藏及轻量深度学习检测研究与实现展开，"
    "完成了隐写算法实现、传统统计检测、轻量深度学习检测以及面向公网与微信小程序的工程扩展。"
)
DEFAULT_ABSTRACT_EN = (
    "This thesis studies image information hiding and lightweight deep-learning-based detection "
    "based on LSB and DCT, covering algorithm implementation, traditional steganalysis, "
    "lightweight CNN detection, and an engineering extension for public web and WeChat mini-program use."
)

CITATION_PATTERN = re.compile(r"(\[\d+(?:[-－]\d+)?\])")


def normalize_body_spacing(text: str) -> str:
    """Remove copy/paste-style spaces around Chinese text while preserving API paths."""
    if re.search(r"[\u4e00-\u9fff]", text):
        text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[A-Za-z0-9])", "", text)
        text = re.sub(r"(?<=[A-Za-z0-9%])\s+(?=[\u4e00-\u9fff])", "", text)
        text = re.sub(r"\s+([，。；：！？、])", r"\1", text)
        text = re.sub(r"([（(])\s+", r"\1", text)
        text = re.sub(r"\s+([）)])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def clean_markdown(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return normalize_body_spacing(text.strip())


def split_markdown_paragraphs(text: str) -> list[str]:
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [clean_markdown(line.strip()) for line in block.splitlines() if line.strip()]
        if lines:
            paragraphs.append(" ".join(lines))
    return paragraphs


def resolve_default_template() -> Path:
    fixed = Path(
        r"C:\Users\倪乙航\Desktop\计工学院毕业设计模板-2026"
        r"\东北大学秦皇岛分校计算机与通信工程学院本科生毕业设计（论文）撰写规范与模版-2026版.docx"
    )
    if fixed.exists():
        return fixed

    candidates = list((Path.home() / "Desktop" / "计工学院毕业设计模板-2026").glob("*.docx"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError("无法定位 2026 论文模板，请通过 --template 显式指定模板路径。")


def load_metadata(metadata_path: Path, override_date: str | None) -> dict:
    metadata = dict(DEFAULT_METADATA)
    if metadata_path.exists():
        loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata.update({key: value for key, value in loaded.items() if value is not None})

    if override_date:
        metadata["date"] = override_date
    elif not metadata.get("date"):
        metadata["date"] = date.today().isoformat()

    for key in ("keywords_zh", "keywords_en"):
        value = metadata.get(key)
        if not isinstance(value, list) or not value:
            metadata[key] = DEFAULT_METADATA[key]

    return metadata


def load_optional_text(path: Path, fallback: str) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return fallback


def set_style_font(style, east_asia: str, latin: str, size_pt: float, *, bold: bool = False) -> None:
    style.font.name = latin
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    r_pr = style._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), latin)
    r_fonts.set(qn("w:hAnsi"), latin)
    r_fonts.set(qn("w:eastAsia"), east_asia)
    r_fonts.set(qn("w:cs"), latin)


def set_run_font(
    run,
    east_asia: str,
    latin: str,
    size_pt: float,
    *,
    bold: bool = False,
    italic: bool = False,
) -> None:
    run.font.name = latin
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), latin)
    r_fonts.set(qn("w:hAnsi"), latin)
    r_fonts.set(qn("w:eastAsia"), east_asia)
    r_fonts.set(qn("w:cs"), latin)


def configure_styles(doc: Document) -> None:
    normal_style = doc.styles["Normal"]
    set_style_font(normal_style, "宋体", "Times New Roman", 12)
    normal_style.paragraph_format.line_spacing = 1.5
    normal_style.paragraph_format.first_line_indent = Pt(0)
    normal_style.paragraph_format.space_before = Pt(0)
    normal_style.paragraph_format.space_after = Pt(0)

    for style_name, size_pt in (("Heading 1", 16), ("Heading 2", 12), ("Heading 3", 12)):
        style = doc.styles[style_name]
        set_style_font(style, "黑体", "Times New Roman", size_pt, bold=False)
        style.paragraph_format.first_line_indent = Pt(0)
        style.paragraph_format.line_spacing = 1.5
        style.paragraph_format.space_before = Pt(6)
        style.paragraph_format.space_after = Pt(6)

    for style_name, east_asia, latin, size_pt, bold in (
        ("TOC 1", "黑体", "Times New Roman", 12, False),
        ("TOC 2", "宋体", "Times New Roman", 12, False),
        ("TOC 3", "宋体", "Times New Roman", 12, False),
        ("目录", "黑体", "Times New Roman", 16, False),
        ("1级标题目录", "黑体", "Times New Roman", 12, False),
        ("2级标题目录", "宋体", "Times New Roman", 12, False),
        ("3级标题目录", "宋体", "Times New Roman", 12, False),
        ("WPSOffice手动目录 1 Char", "黑体", "Times New Roman", 12, False),
    ):
        if style_name in doc.styles:
            style = doc.styles[style_name]
            set_style_font(style, east_asia, latin, size_pt, bold=bold)
            if hasattr(style, "paragraph_format"):
                style.paragraph_format.first_line_indent = Pt(0)
                style.paragraph_format.line_spacing = 1.5
                style.paragraph_format.space_before = Pt(0)
                style.paragraph_format.space_after = Pt(0)

    for style_name, left_indent_pt in (("TOC 1", 0), ("1级标题目录", 0), ("TOC 2", 24), ("2级标题目录", 24), ("TOC 3", 48), ("3级标题目录", 48)):
        if style_name in doc.styles:
            style = doc.styles[style_name]
            if hasattr(style, "paragraph_format"):
                style.paragraph_format.left_indent = Pt(left_indent_pt)
                style.paragraph_format.first_line_indent = Pt(0)

    if "论文正文" in doc.styles:
        body_style = doc.styles["论文正文"]
        set_style_font(body_style, "宋体", "Times New Roman", 12)
        body_style.paragraph_format.line_spacing = 1.5
        body_style.paragraph_format.first_line_indent = Cm(0.85)
        body_style.paragraph_format.space_before = Pt(0)
        body_style.paragraph_format.space_after = Pt(0)

    if "图题" in doc.styles:
        caption_style = doc.styles["图题"]
        set_style_font(caption_style, "宋体", "Times New Roman", 10.5)
        caption_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if "表题" in doc.styles:
        table_caption_style = doc.styles["表题"]
        set_style_font(table_caption_style, "宋体", "Times New Roman", 10.5)
        table_caption_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if "参考文献" in doc.styles:
        ref_style = doc.styles["参考文献"]
        set_style_font(ref_style, "宋体", "Times New Roman", 12)
        ref_style.paragraph_format.line_spacing = 1.5
        ref_style.paragraph_format.left_indent = Cm(0.74)
        ref_style.paragraph_format.first_line_indent = Cm(-0.74)
        ref_style.paragraph_format.space_after = Pt(0)


def clear_document_body(doc: Document) -> None:
    body = doc.element.body
    sect_pr = body.sectPr
    for child in list(body):
        if child is sect_pr:
            continue
        body.remove(child)


def ensure_document_setting(doc: Document, tag_name: str, *, value: str | None = None) -> None:
    settings = doc.settings.element
    target = settings.find(qn(f"w:{tag_name}"))
    if target is None:
        target = OxmlElement(f"w:{tag_name}")
        settings.append(target)
    if value is not None:
        target.set(qn("w:val"), value)


def set_page_number_format(section, *, fmt: str, start: int | None = None) -> None:
    sect_pr = section._sectPr
    target = sect_pr.find(qn("w:pgNumType"))
    if target is None:
        target = OxmlElement("w:pgNumType")
        sect_pr.append(target)
    target.set(qn("w:fmt"), fmt)
    if start is not None:
        target.set(qn("w:start"), str(start))
    elif qn("w:start") in target.attrib:
        del target.attrib[qn("w:start")]


def clear_paragraph(paragraph) -> None:
    p = paragraph._element
    for child in list(p):
        p.remove(child)


def set_header_text(section, text: str) -> None:
    section.header.is_linked_to_previous = False
    header = section.header
    para = header.paragraphs[0]
    clear_paragraph(para)
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run(text)
    set_run_font(run, "黑体", "Times New Roman", 14)


def add_page_number_field(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)
    set_run_font(run, "Times New Roman", "Times New Roman", 10.5)


def set_footer_page_number(section) -> None:
    section.footer.is_linked_to_previous = False
    footer = section.footer
    para = footer.paragraphs[0]
    clear_paragraph(para)
    add_page_number_field(para)


def clear_header_footer(section) -> None:
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    clear_paragraph(section.header.paragraphs[0])
    clear_paragraph(section.footer.paragraphs[0])


def configure_section_layout(section, *, with_header: bool) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.75)
    section.different_first_page_header_footer = False
    if with_header:
        set_header_text(section, HEADER_TEXT)
        set_footer_page_number(section)
    else:
        section.different_first_page_header_footer = True
        clear_header_footer(section)


def add_styled_paragraph(doc: Document, text: str, style_name: str, *, align=None, first_indent: float | None = None):
    para = doc.add_paragraph(style=style_name)
    if align is not None:
        para.alignment = align
    if first_indent is not None:
        para.paragraph_format.first_line_indent = Cm(first_indent)
    run = para.add_run(text)
    if style_name == "论文正文":
        set_run_font(run, "宋体", "Times New Roman", 12)
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif style_name == "参考文献":
        set_run_font(run, "宋体", "Times New Roman", 12)
    elif style_name == "图题":
        set_run_font(run, "宋体", "Times New Roman", 10.5)
    elif style_name == "表题":
        set_run_font(run, "宋体", "Times New Roman", 10.5)
    return para


def add_text_runs(
    paragraph,
    text: str,
    *,
    east_asia: str,
    latin: str,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    superscript_citations: bool = False,
) -> None:
    chunks = re.split(CITATION_PATTERN, text) if superscript_citations else [text]
    for chunk in chunks:
        if not chunk:
            continue
        run = paragraph.add_run(chunk)
        set_run_font(run, east_asia, latin, size_pt, bold=bold, italic=italic)
        if superscript_citations and CITATION_PATTERN.fullmatch(chunk):
            run.font.superscript = True


def format_cover_month(date_text: str) -> str:
    try:
        parsed = datetime.fromisoformat(date_text).date()
        return f"{parsed.year} 年 {parsed.month} 月"
    except ValueError:
        return date_text


def split_cover_text_segments(text: str) -> list[tuple[str, bool]]:
    segments: list[tuple[str, bool]] = []
    current = ""
    current_ascii = False
    for char in text:
        is_ascii = bool(re.fullmatch(r"[A-Za-z0-9\-./]+", char))
        if not current:
            current = char
            current_ascii = is_ascii
            continue
        if is_ascii == current_ascii:
            current += char
            continue
        segments.append((current, current_ascii))
        current = char
        current_ascii = is_ascii
    if current:
        segments.append((current, current_ascii))
    return segments


def add_cover_text_runs(paragraph, text: str, *, ascii_bold: bool = False) -> None:
    for segment, is_ascii in split_cover_text_segments(text):
        run = paragraph.add_run(segment)
        if is_ascii:
            set_run_font(run, "黑体", "Times New Roman", 15, bold=ascii_bold)
        else:
            set_run_font(run, "黑体", "Times New Roman", 15, bold=False)


def add_center_run_paragraph(
    doc: Document,
    text: str,
    *,
    size_pt: float,
    east_asia: str = "黑体",
    latin: str = "Times New Roman",
    bold: bool = False,
    italic: bool = False,
    line_spacing_pt: float | None = None,
    space_before_pt: float = 0,
    space_after_pt: float = 0,
):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.first_line_indent = Cm(0)
    para.paragraph_format.space_before = Pt(space_before_pt)
    para.paragraph_format.space_after = Pt(space_after_pt)
    if line_spacing_pt is not None:
        para.paragraph_format.line_spacing = Pt(line_spacing_pt)
    run = para.add_run(text)
    set_run_font(run, east_asia, latin, size_pt, bold=bold, italic=italic)
    return para


def add_plain_text_paragraph(
    doc: Document,
    text: str,
    *,
    east_asia: str,
    latin: str,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    first_line_indent_pt: float = 0,
    left_indent_pt: float = 0,
    hanging_indent_pt: float | None = None,
    line_spacing: float = 1.5,
    exact_line_spacing_pt: float | None = None,
    space_before_pt: float = 0,
    space_after_pt: float = 0,
):
    para = doc.add_paragraph()
    para.alignment = align
    para.paragraph_format.space_before = Pt(space_before_pt)
    para.paragraph_format.space_after = Pt(space_after_pt)
    para.paragraph_format.left_indent = Pt(left_indent_pt)
    if hanging_indent_pt is not None:
        para.paragraph_format.left_indent = Pt(hanging_indent_pt)
        para.paragraph_format.first_line_indent = Pt(-hanging_indent_pt)
    else:
        para.paragraph_format.first_line_indent = Pt(first_line_indent_pt)
    if exact_line_spacing_pt is not None:
        para.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        para.paragraph_format.line_spacing = Pt(exact_line_spacing_pt)
    else:
        para.paragraph_format.line_spacing = line_spacing
    add_text_runs(
        para,
        text,
        east_asia=east_asia,
        latin=latin,
        size_pt=size_pt,
        bold=bold,
        italic=italic,
    )
    return para


def extract_template_cover_images(template_path: Path) -> tuple[Path | None, Path | None]:
    output_dir = Path(__file__).resolve().parents[1] / "tmp" / "paper_template_media"
    output_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(template_path) as archive:
        for member in archive.namelist():
            if not member.startswith("word/media/"):
                continue
            target = output_dir / Path(member).name
            target.write_bytes(archive.read(member))

    emblem_path = next((output_dir / name for name in ("image1.png", "image1.jpg", "image1.jpeg") if (output_dir / name).exists()), None)
    wordmark_path = next((output_dir / name for name in ("image2.jpeg", "image2.jpg", "image2.png") if (output_dir / name).exists()), None)
    return emblem_path, wordmark_path


def add_picture_paragraph(
    doc: Document,
    image_path: Path | None,
    *,
    width_pt: float,
    space_before_pt: float = 0,
    space_after_pt: float = 0,
) -> None:
    if image_path is None or not image_path.exists():
        return

    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.first_line_indent = Pt(0)
    para.paragraph_format.space_before = Pt(space_before_pt)
    para.paragraph_format.space_after = Pt(space_after_pt)
    run = para.add_run()
    run.add_picture(str(image_path), width=Pt(width_pt))


def add_cover_page(doc: Document, metadata: dict, template_path: Path) -> None:
    emblem_path, wordmark_path = extract_template_cover_images(template_path)
    add_picture_paragraph(doc, emblem_path, width_pt=117.5, space_after_pt=6)
    add_picture_paragraph(doc, wordmark_path, width_pt=396.75, space_after_pt=18)
    add_center_run_paragraph(doc, "毕业论文", size_pt=36, east_asia="黑体", bold=False, space_after_pt=12)

    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_para.paragraph_format.first_line_indent = Cm(0)
    title_para.paragraph_format.line_spacing = Pt(32)
    title_run = title_para.add_run(metadata["title"])
    set_run_font(title_run, "黑体", "Times New Roman", 22, bold=True)

    doc.add_paragraph()

    cover_table = doc.add_table(rows=5, cols=2)
    cover_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cover_table.autofit = False
    cover_rows = [
        ("院    别", metadata["college"]),
        ("专业名称", metadata["major"]),
        ("班级学号", f"{metadata.get('class_name', '')}-{metadata['student_id']}"),
        ("学生姓名", metadata["author"]),
        ("指导教师", metadata["advisor"]),
    ]
    row_heights = [43.25, 30.8, 30.0, 29.25, 29.25]
    for row_index, (row, (label, value)) in enumerate(zip(cover_table.rows, cover_rows)):
        row.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
        row.height = Pt(row_heights[row_index])
        left_cell = row.cells[0]
        right_cell = row.cells[1]
        left_cell.width = Pt(102.6)
        right_cell.width = Pt(238.35)
        left_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        right_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_border(left_cell)
        set_cell_border(right_cell, bottom="thin")

        left_para = left_cell.paragraphs[0]
        left_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        left_para.paragraph_format.first_line_indent = Cm(0)
        left_para.paragraph_format.line_spacing = 1.0
        clear_paragraph(left_para)
        add_cover_text_runs(left_para, label, ascii_bold=False)

        right_para = right_cell.paragraphs[0]
        right_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        right_para.paragraph_format.first_line_indent = Cm(0)
        right_para.paragraph_format.line_spacing = 1.0
        clear_paragraph(right_para)
        add_cover_text_runs(right_para, value, ascii_bold=("班级学号" in label))

    date_para = doc.add_paragraph()
    date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    date_para.paragraph_format.first_line_indent = Cm(0)
    add_cover_text_runs(date_para, format_cover_month(metadata["date"]), ascii_bold=True)


def add_statement_page(doc: Document) -> None:
    add_center_run_paragraph(
        doc,
        "郑 重 声 明",
        size_pt=22,
        east_asia="宋体",
        bold=True,
        space_before_pt=7.8,
        space_after_pt=7.8,
    )
    doc.add_paragraph()
    statement = (
        "本人呈交的学位论文，是在导师的指导下，独立进行研究工作所取得的成果，所有数据、图片资料真实可靠。"
        "尽我所知，除文中已经注明引用的内容外，本学位论文的研究成果不包含他人享有著作权的内容。"
        "对本论文所涉及的研究工作做出贡献的其他个人和集体，均已在文中以明确的方式标明。"
        "本学位论文的知识产权归属于培养单位。"
    )
    add_plain_text_paragraph(
        doc,
        statement,
        east_asia="宋体",
        latin="Times New Roman",
        size_pt=14,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        first_line_indent_pt=28,
        line_spacing=1.5,
    )
    doc.add_paragraph()
    doc.add_paragraph()
    add_plain_text_paragraph(
        doc,
        "本人签名：              日期：",
        east_asia="宋体",
        latin="Times New Roman",
        size_pt=14,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        first_line_indent_pt=28,
        exact_line_spacing_pt=22,
    )


def add_keywords_paragraph(doc: Document, label: str, keywords: list[str], *, english: bool) -> None:
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.LEFT if english else WD_ALIGN_PARAGRAPH.JUSTIFY
    para.paragraph_format.left_indent = Pt(62.35 if english else 48)
    para.paragraph_format.first_line_indent = Pt(-62.35 if english else -48)
    para.paragraph_format.line_spacing = 1.5
    para.paragraph_format.space_before = Pt(12)
    para.paragraph_format.space_after = Pt(0)
    run_label = para.add_run(label)
    run_value = para.add_run("; ".join(keywords) if english else "；".join(keywords))
    if english:
        set_run_font(run_label, "Times New Roman", "Times New Roman", 12, bold=False)
        set_run_font(run_value, "Times New Roman", "Times New Roman", 12)
    else:
        set_run_font(run_label, "黑体", "Times New Roman", 12, bold=False)
        set_run_font(run_value, "宋体", "Times New Roman", 12)


def add_abstract_pages(doc: Document, metadata: dict, abstract_zh: str, abstract_en: str) -> None:
    add_center_run_paragraph(doc, metadata["title"], size_pt=15, east_asia="黑体", bold=False, space_before_pt=6, space_after_pt=6)
    add_center_run_paragraph(doc, "摘    要", size_pt=16, east_asia="黑体", bold=False, space_before_pt=6, space_after_pt=6)
    for paragraph_text in split_markdown_paragraphs(abstract_zh):
        add_plain_text_paragraph(
            doc,
            paragraph_text,
            east_asia="宋体",
            latin="Times New Roman",
            size_pt=12,
            align=WD_ALIGN_PARAGRAPH.JUSTIFY,
            first_line_indent_pt=24,
            line_spacing=1.5,
        )
    add_keywords_paragraph(doc, "关键词：", metadata["keywords_zh"], english=False)

    doc.add_page_break()

    add_center_run_paragraph(
        doc,
        metadata["english_title"],
        size_pt=15,
        east_asia="Times New Roman",
        latin="Times New Roman",
        bold=True,
        space_before_pt=6,
        space_after_pt=6,
    )
    add_center_run_paragraph(
        doc,
        "Abstract",
        size_pt=16,
        east_asia="Times New Roman",
        latin="Times New Roman",
        bold=True,
        space_before_pt=6,
        space_after_pt=6,
    )
    for paragraph_text in split_markdown_paragraphs(abstract_en):
        add_plain_text_paragraph(
            doc,
            paragraph_text,
            east_asia="Times New Roman",
            latin="Times New Roman",
            size_pt=12,
            align=WD_ALIGN_PARAGRAPH.JUSTIFY,
            first_line_indent_pt=24,
            line_spacing=1.5,
        )
    add_keywords_paragraph(doc, "Key words: ", metadata["keywords_en"], english=True)


def add_toc_field(paragraph) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = r'TOC \o "1-3" \h \z \u'
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "目录将在更新域后显示"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(separate)
    run._r.append(placeholder)
    run._r.append(end)
    set_run_font(run, "宋体", "Times New Roman", 12)


def add_toc_page(doc: Document) -> None:
    add_center_run_paragraph(doc, "目    录", size_pt=16, east_asia="黑体", bold=False, space_before_pt=6, space_after_pt=6)
    toc_para = doc.add_paragraph()
    toc_para.paragraph_format.first_line_indent = Pt(0)
    toc_para.paragraph_format.line_spacing = 1.5
    toc_para.paragraph_format.space_before = Pt(0)
    toc_para.paragraph_format.space_after = Pt(0)
    add_toc_field(toc_para)


def is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def is_table_separator(line: str) -> bool:
    cells = [part.strip() for part in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def split_table_row(line: str) -> list[str]:
    return [clean_markdown(part.strip()) for part in line.strip().strip("|").split("|")]


def set_cell_border(
    cell,
    *,
    top: str = "none",
    bottom: str = "none",
    left: str = "none",
    right: str = "none",
) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    settings = {
        "top": top,
        "bottom": bottom,
        "left": left,
        "right": right,
    }
    for side in ("top", "left", "bottom", "right"):
        element = borders.find(qn(f"w:{side}"))
        if element is None:
            element = OxmlElement(f"w:{side}")
            borders.append(element)
        border_kind = settings[side]
        if border_kind == "thick":
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), "12")
        elif border_kind == "thin":
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), "4")
        else:
            element.set(qn("w:val"), "nil")
            element.set(qn("w:sz"), "0")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "000000")


def repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    column_count = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=column_count)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    repeat_table_header(table.rows[0])

    for row_idx, row in enumerate(rows):
        for col_idx in range(column_count):
            cell = table.cell(row_idx, col_idx)
            cell.text = row[col_idx] if col_idx < len(row) else ""
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            top_border = "thick" if row_idx == 0 else "none"
            bottom_border = "thin" if row_idx == 0 else ("thick" if row_idx == len(rows) - 1 else "none")
            set_cell_border(cell, top=top_border, bottom=bottom_border)
            for para in cell.paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                para.paragraph_format.first_line_indent = Cm(0)
                para.paragraph_format.line_spacing = 1.0
                if not para.runs:
                    para.add_run()
                for run in para.runs:
                    set_run_font(run, "宋体", "Times New Roman", 10.5, bold=(row_idx == 0))


def parse_markdown_image(line: str) -> tuple[str, str] | None:
    match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip())
    if not match:
        return None
    return clean_markdown(match.group(1).strip()), match.group(2).strip()


def add_markdown_image(doc: Document, source_path: Path, alt_text: str, image_path_text: str) -> None:
    image_path = Path(image_path_text)
    if not image_path.is_absolute():
        image_path = (source_path.parent / image_path).resolve()
    if not image_path.exists():
        add_styled_paragraph(doc, f"[未找到图片] {image_path}", "论文正文")
        return

    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.first_line_indent = Cm(0)
    para.paragraph_format.keep_with_next = True
    run = para.add_run()
    run.add_picture(str(image_path), width=Cm(15.5))

    if alt_text:
        caption = add_styled_paragraph(doc, alt_text, "图题", align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=0)
        caption.paragraph_format.keep_together = True


def format_level1_heading(text: str) -> str:
    match = re.fullmatch(r"第\s*(\d+)\s*章\s*(.+)", text)
    if match:
        return f"{match.group(1)} {match.group(2).strip()}"
    return text


def add_heading(doc: Document, text: str, level: int) -> None:
    style_name = {1: "Heading 1", 2: "Heading 2", 3: "Heading 3"}.get(level, "Heading 3")
    para = doc.add_paragraph(style=style_name)
    para.paragraph_format.first_line_indent = Cm(0)
    para.paragraph_format.keep_with_next = True
    rendered_text = format_level1_heading(text) if level == 1 else text
    run = para.add_run(rendered_text)
    if level == 1:
        set_run_font(run, "黑体", "Times New Roman", 16, bold=False)
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif level == 2:
        set_run_font(run, "黑体", "Times New Roman", 12, bold=False)
    else:
        set_run_font(run, "黑体", "Times New Roman", 12, bold=False)


def add_reference_paragraph(doc: Document, text: str) -> None:
    # Keep manual [n] labels. The template's reference style may carry automatic
    # numbering in some Word versions, which would duplicate the label.
    para = doc.add_paragraph(style="Normal")
    para.paragraph_format.left_indent = Cm(0.74)
    para.paragraph_format.first_line_indent = Cm(-0.74)
    para.paragraph_format.line_spacing = 1.5
    add_text_runs(
        para,
        text,
        east_asia="宋体",
        latin="Times New Roman",
        size_pt=12,
    )


def add_body_paragraph(doc: Document, text: str) -> None:
    para = doc.add_paragraph(style="论文正文")
    para.paragraph_format.first_line_indent = Cm(0.85)
    para.paragraph_format.line_spacing = 1.5
    para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_text_runs(
        para,
        clean_markdown(text),
        east_asia="宋体",
        latin="Times New Roman",
        size_pt=12,
        superscript_citations=True,
    )


def add_list_paragraph(doc: Document, text: str) -> None:
    para = doc.add_paragraph(style="论文正文")
    para.paragraph_format.first_line_indent = Cm(0)
    para.paragraph_format.left_indent = Cm(0.85)
    para.paragraph_format.line_spacing = 1.5
    para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_text_runs(
        para,
        clean_markdown(text),
        east_asia="宋体",
        latin="Times New Roman",
        size_pt=12,
        superscript_citations=True,
    )


def collect_list_text(lines: list[str], start_index: int) -> tuple[str, int]:
    parts = [lines[start_index].strip()]
    index = start_index + 1
    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()
        if not stripped:
            break
        if stripped.startswith("#") or is_table_line(stripped):
            break
        if parse_markdown_image(stripped):
            break
        if re.match(r"^[-*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            break
        parts.append(stripped)
        index += 1
    return " ".join(parts), index


def parse_markdown_into_doc(doc: Document, text: str, source_path: Path) -> None:
    in_references = source_path.name == "ch07_references.md"
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped:
            index += 1
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            add_heading(doc, clean_markdown(stripped[level:].strip()), min(level, 3))
            index += 1
            continue

        image_match = parse_markdown_image(stripped)
        if image_match:
            alt_text, image_path_text = image_match
            add_markdown_image(doc, source_path, alt_text, image_path_text)
            index += 1
            continue

        if is_table_line(stripped):
            table_lines: list[str] = []
            while index < len(lines) and is_table_line(lines[index].strip()):
                table_lines.append(lines[index].strip())
                index += 1
            rows = [split_table_row(line) for line in table_lines if not is_table_separator(line)]
            add_table(doc, rows)
            continue

        if in_references and re.match(r"^(?:\[\d+\]|\d+\.)\s+", stripped):
            add_reference_paragraph(doc, clean_markdown(stripped))
            index += 1
            continue

        if re.match(r"^表\d+[-－]\d+", stripped):
            caption = add_styled_paragraph(
                doc,
                clean_markdown(stripped),
                "表题",
                align=WD_ALIGN_PARAGRAPH.CENTER,
                first_indent=0,
            )
            caption.paragraph_format.keep_with_next = True
            index += 1
            continue

        if re.match(r"^[-*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            list_text, next_index = collect_list_text(lines, index)
            add_list_paragraph(doc, clean_markdown(list_text))
            index = next_index
            continue

        paragraph_lines = [stripped]
        index += 1
        while index < len(lines):
            next_line = lines[index].strip()
            if (
                not next_line
                or next_line.startswith("#")
                or is_table_line(next_line)
                or parse_markdown_image(next_line)
                or re.match(r"^表\d+[-－]\d+", next_line)
                or re.match(r"^[-*]\s+", next_line)
                or re.match(r"^\d+\.\s+", next_line)
            ):
                break
            paragraph_lines.append(next_line)
            index += 1
        add_body_paragraph(doc, " ".join(paragraph_lines))


def build_document(
    chapter_paths: list[Path],
    output_path: Path,
    metadata: dict,
    abstract_zh: str,
    abstract_en: str,
    template_path: Path,
) -> None:
    doc = Document(str(template_path))
    configure_styles(doc)
    clear_document_body(doc)
    ensure_document_setting(doc, "mirrorMargins")
    ensure_document_setting(doc, "updateFields", value="true")

    core = doc.core_properties
    core.title = metadata["title"]
    core.author = metadata["author"]
    core.subject = metadata["thesis_type"]
    core.comments = "基于 2026 模板自动重建的本科毕业设计论文终稿。"
    core.keywords = ",".join(metadata["keywords_zh"])

    cover_section = doc.sections[0]
    configure_section_layout(cover_section, with_header=False)
    add_cover_page(doc, metadata, template_path)

    statement_section = doc.add_section(WD_SECTION_START.NEW_PAGE)
    configure_section_layout(statement_section, with_header=False)
    add_statement_page(doc)

    abstract_section = doc.add_section(WD_SECTION_START.ODD_PAGE)
    configure_section_layout(abstract_section, with_header=True)
    set_page_number_format(abstract_section, fmt="upperRoman", start=1)
    add_abstract_pages(doc, metadata, abstract_zh, abstract_en)

    toc_section = doc.add_section(WD_SECTION_START.ODD_PAGE)
    configure_section_layout(toc_section, with_header=True)
    set_page_number_format(toc_section, fmt="upperRoman")
    add_toc_page(doc)

    # The template requires the first body page to be on an odd page. A plain
    # odd-page section break creates an automatic blank sheet without visible
    # header/footer in Word, so create a real one-page blank section instead.
    blank_section = doc.add_section(WD_SECTION_START.NEW_PAGE)
    configure_section_layout(blank_section, with_header=True)
    set_page_number_format(blank_section, fmt="upperRoman")
    blank_para = doc.add_paragraph()
    blank_para.paragraph_format.first_line_indent = Cm(0)
    blank_para.paragraph_format.space_before = Pt(0)
    blank_para.paragraph_format.space_after = Pt(0)

    body_section = doc.add_section(WD_SECTION_START.NEW_PAGE)
    configure_section_layout(body_section, with_header=True)
    set_page_number_format(body_section, fmt="decimal", start=1)

    for index, chapter_path in enumerate(chapter_paths):
        if index > 0:
            doc.add_page_break()
        parse_markdown_into_doc(doc, chapter_path.read_text(encoding="utf-8"), chapter_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)


def parse_args() -> ArgumentParser:
    parser = ArgumentParser(description="Generate a template-based undergraduate thesis DOCX from markdown chapters.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output DOCX path. Defaults to docs/paper/基于LSB与DCT的图像信息隐藏及轻量深度学习检测研究与实现_论文模板终稿.docx",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Optional JSON metadata path. Defaults to docs/paper/paper_metadata.json",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=None,
        help="2026 thesis template DOCX path.",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Date shown on the cover page. Overrides metadata date when provided.",
    )
    return parser


def paper_chapter_order(path: Path) -> tuple[int, str]:
    order = {
        "ch01_intro.md": 1,
        "ch02_background.md": 2,
        "ch03_stego.md": 3,
        "ch04_detection.md": 4,
        "ch05_experiments.md": 5,
        "ch06_conclusion.md": 6,
        "ch08_acknowledgements.md": 7,
        "ch07_references.md": 8,
        "ch09_appendix.md": 9,
    }
    return (order.get(path.name, 100), path.name)


def main() -> None:
    parser = parse_args()
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    paper_dir = root / "docs" / "paper"
    chapter_dir = paper_dir / "chapters"
    chapter_paths = sorted(chapter_dir.glob("ch*.md"), key=paper_chapter_order)
    if not chapter_paths:
        raise SystemExit(f"No chapter markdown files found in: {chapter_dir}")

    metadata_path = args.metadata or (paper_dir / DEFAULT_METADATA_NAME)
    metadata = load_metadata(metadata_path, args.date)
    abstract_zh = load_optional_text(paper_dir / DEFAULT_ABSTRACT_ZH_NAME, DEFAULT_ABSTRACT_ZH)
    abstract_en = load_optional_text(paper_dir / DEFAULT_ABSTRACT_EN_NAME, DEFAULT_ABSTRACT_EN)
    template_path = (args.template or resolve_default_template()).resolve()
    output_path = args.output or (paper_dir / DEFAULT_OUTPUT_NAME)

    build_document(chapter_paths, output_path, metadata, abstract_zh, abstract_en, template_path)
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
