from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "docs" / "paper"
CHAPTER_DIR = PAPER_DIR / "chapters"


SOURCE_FILES = [
    PAPER_DIR / "abstract_zh.md",
    PAPER_DIR / "abstract_en.md",
    *[CHAPTER_DIR / name for name in [
        "ch01_intro.md",
        "ch02_background.md",
        "ch03_stego.md",
        "ch04_detection.md",
        "ch05_experiments.md",
        "ch06_conclusion.md",
        "ch09_appendix.md",
    ]],
]


def compress_numbers(numbers: list[int]) -> str:
    if not numbers:
        return ""
    result: list[str] = []
    start = prev = numbers[0]
    for number in numbers[1:]:
        if number == prev + 1:
            prev = number
            continue
        if start == prev:
            result.append(str(start))
        elif prev == start + 1:
            result.extend([str(start), str(prev)])
        else:
            result.append(f"{start}-{prev}")
        start = prev = number
    if start == prev:
        result.append(str(start))
    elif prev == start + 1:
        result.extend([str(start), str(prev)])
    else:
        result.append(f"{start}-{prev}")
    return ",".join(result)


def compress_adjacent_citations(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        nums = [int(n) for n in re.findall(r"\d+", match.group(0))]
        return f"[{compress_numbers(nums)}]"

    text = re.sub(r"(?:\[\d+\]\s*){2,}", repl, text)

    def normalize_single(match: re.Match[str]) -> str:
        raw = match.group(1)
        nums: list[int] = []
        for part in re.split(r"[,，]\s*", raw):
            if "-" in part or "－" in part:
                a, b = re.split(r"[-－]", part)
                nums.extend(range(int(a), int(b) + 1))
            elif part.strip():
                nums.append(int(part))
        return f"[{compress_numbers(nums)}]"

    return re.sub(r"\[([0-9,\-－，\s]+)\]", normalize_single, text)


def normalize_cjk_ascii_spaces(line: str) -> str:
    if line.startswith("#"):
        return line
    if line.startswith("|") or re.match(r"^\[\d+\]", line.strip()):
        return line
    if not re.search(r"[\u4e00-\u9fff]", line):
        return line
    line = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[A-Za-z0-9/])", "", line)
    line = re.sub(r"(?<=[A-Za-z0-9%])\s+(?=[\u4e00-\u9fff])", "", line)
    # Do not collapse spaces around "/" globally: API paths such as "GET /" and
    # "POST /api/analyze" are semantically clearer with the method/path gap.
    line = re.sub(r"\s*\+\s*", "+", line)
    line = line.replace("“", "“").replace("”", "”")
    return line


def cleanup_text(text: str) -> str:
    text = compress_adjacent_citations(text)
    lines = [normalize_cjk_ascii_spaces(line.rstrip()) for line in text.splitlines()]
    return "\n".join(lines).rstrip() + "\n"


def parse_references() -> dict[int, str]:
    references: dict[int, str] = {}
    ref_path = CHAPTER_DIR / "ch07_references.md"
    for line in ref_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\[(\d+)\]\s*(.+)$", line.strip())
        if m:
            references[int(m.group(1))] = m.group(2)
    return references


def collect_first_citation_order(texts: list[str]) -> list[int]:
    order: list[int] = []
    for text in texts:
        for match in re.finditer(r"\[([0-9,\-，－\s]+)\]", text):
            raw = match.group(1)
            numbers: list[int] = []
            for part in re.split(r"[,，]\s*", raw):
                if not part.strip():
                    continue
                if "-" in part or "－" in part:
                    a, b = re.split(r"[-－]", part)
                    numbers.extend(range(int(a), int(b) + 1))
                else:
                    numbers.append(int(part))
            for number in numbers:
                if number not in order:
                    order.append(number)
    return order


def remap_citations(text: str, mapping: dict[int, int]) -> str:
    def repl(match: re.Match[str]) -> str:
        raw = match.group(1)
        numbers: list[int] = []
        for part in re.split(r"[,，]\s*", raw):
            if not part.strip():
                continue
            if "-" in part or "－" in part:
                a, b = re.split(r"[-－]", part)
                numbers.extend(range(int(a), int(b) + 1))
            else:
                numbers.append(int(part))
        remapped = [mapping[n] for n in numbers if n in mapping]
        return f"[{compress_numbers(remapped)}]"

    return re.sub(r"\[([0-9,\-，－\s]+)\]", repl, text)


def main() -> None:
    for path in SOURCE_FILES:
        if path.exists():
            path.write_text(cleanup_text(path.read_text(encoding="utf-8")), encoding="utf-8")

    texts = [path.read_text(encoding="utf-8") for path in SOURCE_FILES if path.exists()]
    references = parse_references()
    order = collect_first_citation_order(texts)
    # Keep uncited references at the end only if they exist; the revised source cites all current references.
    for number in references:
        if number not in order:
            order.append(number)
    mapping = {old: new for new, old in enumerate(order, start=1)}

    for path in SOURCE_FILES:
        if path.exists():
            path.write_text(remap_citations(path.read_text(encoding="utf-8"), mapping), encoding="utf-8")

    ref_lines = ["# 参考文献", ""]
    for new_number, old_number in enumerate(order, start=1):
        if old_number in references:
            ref_lines.append(f"[{new_number}] {references[old_number]}")
    (CHAPTER_DIR / "ch07_references.md").write_text("\n".join(ref_lines).rstrip() + "\n", encoding="utf-8")

    print("citation_order", order)
    print("mapping", mapping)


if __name__ == "__main__":
    main()
