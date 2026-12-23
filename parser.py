#!/usr/bin/env python3
"""Простой парсер цифровых PDF через PyMuPDF.
Извлекает текст постранично и метаданные документа.
Подходит для PDF с текстовым слоем (созданных из Word, LaTeX и т.п.).
Сканы без текстового слоя не распознаёт — для них нужен OCR.
Установка зависимости:
    pip install pymupdf
Использование:
    python pdf_parser.py document.pdf
    python pdf_parser.py document.pdf -o document.txt
    python pdf_parser.py document.pdf -o document.json
    python pdf_parser.py document.pdf --pages 2-4
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import pymupdf
def parse_page_range(spec: str | None, total: int) -> list[int]:
    """Превращает '2-4,7' в [2, 3, 4, 7] (нумерация с единицы)."""
    if not spec:
        return list(range(1, total + 1))
    numbers: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = (int(x) for x in part.split("-", 1))
            numbers.extend(range(start, end + 1))
        else:
            numbers.append(int(part))
    valid = [n for n in numbers if 1 <= n <= total]
    if not valid:
        raise ValueError(f"нет страниц в диапазоне {spec!r} (всего страниц: {total})")
    return valid
def parse_pdf(path: Path, pages_spec: str | None = None) -> dict:
    """Читает PDF и возвращает метаданные и текст страниц."""
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("документ защищён паролем")
        pages = []
        for number in parse_page_range(pages_spec, doc.page_count):
            page = doc[number - 1]
            text = page.get_text("text").strip()
            pages.append(
                {
                    "page": number,
                    "text": text,
                    "chars": len(text),
                    "images": len(page.get_images(full=True)),
                }
            )
        meta = doc.metadata or {}
        return {
            "file": str(path),
            "page_count": doc.page_count,
            "title": meta.get("title") or "",
            "author": meta.get("author") or "",
            "created": meta.get("creationDate") or "",
            "pages": pages,
        }
def render_text(data: dict) -> str:
    """Собирает текст страниц в один читаемый текст."""
    chunks = [
        f"{data['title'] or Path(data['file']).name}",
        f"Страниц: {data['page_count']}"
        + (f", автор: {data['author']}" if data["author"] else ""),
    ]
    for page in data["pages"]:
        chunks.append(f"\n----- Страница {page['page']} -----\n")
        chunks.append(page["text"] or "[текста нет]")
    return "\n".join(chunks)
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Извлечь текст из цифрового PDF (PyMuPDF)."
    )
    parser.add_argument("pdf", type=Path, help="путь к PDF-файлу")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="куда сохранить: .txt (текст) или .json (структура)",
    )
    parser.add_argument(
        "--pages",
        help="страницы, например '1-3,7'; по умолчанию все",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    if not args.pdf.is_file():
        parser.error(f"файл не найден: {args.pdf}")
    try:
        data = parse_pdf(args.pdf, args.pages)
    except (ValueError, pymupdf.FileDataError) as exc:
        parser.error(str(exc))
    if all(not page["text"] for page in data["pages"]):
        print(
            "Внимание: текстовый слой не найден — похоже, это скан; нужен OCR.",
            file=sys.stderr,
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix.lower() == ".json":
            content = json.dumps(data, ensure_ascii=False, indent=2)
        else:
            content = render_text(data)
        args.output.write_text(content, encoding="utf-8")
        print(
            f"Сохранено: {args.output} "
            f"({len(data['pages'])} стр., {data['page_count']} всего)"
        )
    else:
        print(render_text(data))
if __name__ == "__main__":
    main()
