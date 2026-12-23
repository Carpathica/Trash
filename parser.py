from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # старые версии PyMuPDF
    import fitz


def extract_pdf_text(pdf_path: Path) -> str:
    """Извлекает текст всех страниц PDF в визуальном порядке чтения."""
    pages: list[str] = []
    has_text = False

    with fitz.open(pdf_path) as document:
        for number, page in enumerate(document, start=1):
            # sort=True упорядочивает блоки так, как они идут визуально.
            page_text = page.get_text("text", sort=True).strip()
            has_text = has_text or bool(page_text)
            pages.append(f"=== Страница {number} ===\n{page_text}")

    if not has_text:
        raise ValueError(
            "Текстовый слой не извлечён: похоже, это скан, для него нужен OCR."
        )

    return "\n\n".join(pages).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Извлечь текст из цифрового PDF (PyMuPDF), без отправки на сервер."
    )
    parser.add_argument("pdf", type=Path, help="путь к цифровому PDF")
    parser.add_argument(
        "--text-output",
        type=Path,
        help="куда сохранить извлечённый текст (необязательно)",
    )
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()

    if not args.pdf.is_file():
        raise SystemExit(f"PDF не найден: {args.pdf}")

    try:
        text = extract_pdf_text(args.pdf)
    except ValueError as exc:
        raise SystemExit(str(exc))

    print(f"Извлечено {len(text)} символов из {args.pdf.name}")

    if args.text_output:
        args.text_output.parent.mkdir(parents=True, exist_ok=True)
        args.text_output.write_text(text, encoding="utf-8")
        print(f"Текст сохранён: {args.text_output}")


if __name__ == "__main__":
    main()
