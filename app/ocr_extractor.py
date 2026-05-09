"""
OCR Extraction Layer
--------------------
Multi-library OCR with automatic method selection.

Strategy:
- PyMuPDF    → native text extraction for digital PDFs (fast, high quality)
- pdfplumber → structured table/layout extraction for complex PDFs
- Tesseract  → OCR fallback for scanned/image-based documents (optional)

Tesseract is imported optionally — if not installed, the pipeline still works
for digital PDFs and text files using PyMuPDF and pdfplumber.
"""

import os
from dataclasses import dataclass
from enum import Enum

import pymupdf as fitz          # PyMuPDF 1.25+
import pdfplumber
from PIL import Image
import io

# Tesseract is optional — pipeline works without it for digital PDFs
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("[OCR] pytesseract not available — Tesseract fallback disabled")


class ExtractionMethod(str, Enum):
    PYMUPDF = "pymupdf"
    PDFPLUMBER = "pdfplumber"
    TESSERACT = "tesseract"
    TEXT = "text"


@dataclass
class ExtractionResult:
    text: str
    method: ExtractionMethod
    confidence: float
    page_count: int
    warnings: list[str]


class OCRExtractor:
    """
    Multi-library OCR extractor with automatic method selection.
    Runs PyMuPDF and pdfplumber first (no API cost, fast).
    Falls back to Tesseract for scanned/image PDFs if available.
    """

    def extract(self, file_path: str) -> ExtractionResult:
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".txt":
            return self._extract_text_file(file_path)
        elif ext == ".pdf":
            return self._extract_pdf(file_path)
        elif ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
            return self._extract_image(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    def _extract_text_file(self, file_path: str) -> ExtractionResult:
        """Direct text file reading — used for .txt sample files."""
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        return ExtractionResult(
            text=text.strip(),
            method=ExtractionMethod.TEXT,
            confidence=self._score_text(text),
            page_count=1,
            warnings=[]
        )

    def _extract_pdf(self, file_path: str) -> ExtractionResult:
        warnings = []

        pymupdf_result = self._try_pymupdf(file_path)
        pdfplumber_result = self._try_pdfplumber(file_path)
        best = self._select_best(pymupdf_result, pdfplumber_result)

        if best.confidence < 0.4:
            if TESSERACT_AVAILABLE:
                warnings.append(
                    f"Low confidence ({best.confidence:.2f}) from {best.method}. "
                    "Falling back to Tesseract OCR."
                )
                tesseract_result = self._try_tesseract_on_pdf(file_path)
                if tesseract_result.confidence > best.confidence:
                    tesseract_result.warnings = warnings
                    return tesseract_result
            else:
                warnings.append(
                    f"Low confidence ({best.confidence:.2f}) from {best.method}. "
                    "Tesseract not available for fallback — manual review recommended."
                )

        best.warnings = warnings
        return best

    def _try_pymupdf(self, file_path: str) -> ExtractionResult:
        try:
            doc = fitz.open(file_path)
            pages = [page.get_text() for page in doc]
            text = "\n\n".join(pages)
            doc.close()
            return ExtractionResult(
                text=text.strip(),
                method=ExtractionMethod.PYMUPDF,
                confidence=self._score_text(text),
                page_count=len(pages),
                warnings=[]
            )
        except Exception as e:
            return ExtractionResult(
                text="", method=ExtractionMethod.PYMUPDF,
                confidence=0.0, page_count=0, warnings=[str(e)]
            )

    def _try_pdfplumber(self, file_path: str) -> ExtractionResult:
        try:
            pages = []
            with pdfplumber.open(file_path) as pdf:
                page_count = len(pdf.pages)
                for page in pdf.pages:
                    text = page.extract_text() or ""
                    for table in page.extract_tables():
                        for row in table:
                            if row:
                                text += "\n" + " | ".join(
                                    str(c) if c else "" for c in row
                                )
                    pages.append(text)
            text = "\n\n".join(pages)
            return ExtractionResult(
                text=text.strip(),
                method=ExtractionMethod.PDFPLUMBER,
                confidence=self._score_text(text),
                page_count=page_count,
                warnings=[]
            )
        except Exception as e:
            return ExtractionResult(
                text="", method=ExtractionMethod.PDFPLUMBER,
                confidence=0.0, page_count=0, warnings=[str(e)]
            )

    def _try_tesseract_on_pdf(self, file_path: str) -> ExtractionResult:
        if not TESSERACT_AVAILABLE:
            return ExtractionResult(
                text="", method=ExtractionMethod.TESSERACT,
                confidence=0.0, page_count=0,
                warnings=["Tesseract not installed"]
            )
        try:
            doc = fitz.open(file_path)
            pages_text = []
            for page in doc:
                mat = fitz.Matrix(300 / 72, 300 / 72)
                pix = page.get_pixmap(matrix=mat)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                pages_text.append(pytesseract.image_to_string(img, config="--psm 6"))
            doc.close()
            text = "\n\n".join(pages_text)
            return ExtractionResult(
                text=text.strip(),
                method=ExtractionMethod.TESSERACT,
                confidence=self._score_text(text),
                page_count=len(pages_text),
                warnings=[]
            )
        except Exception as e:
            return ExtractionResult(
                text="", method=ExtractionMethod.TESSERACT,
                confidence=0.0, page_count=0, warnings=[str(e)]
            )

    def _extract_image(self, file_path: str) -> ExtractionResult:
        if not TESSERACT_AVAILABLE:
            return ExtractionResult(
                text="", method=ExtractionMethod.TESSERACT,
                confidence=0.0, page_count=1,
                warnings=["Tesseract not installed — cannot process image files"]
            )
        try:
            img = Image.open(file_path)
            text = pytesseract.image_to_string(img, config="--psm 6")
            return ExtractionResult(
                text=text.strip(),
                method=ExtractionMethod.TESSERACT,
                confidence=self._score_text(text),
                page_count=1,
                warnings=[]
            )
        except Exception as e:
            return ExtractionResult(
                text="", method=ExtractionMethod.TESSERACT,
                confidence=0.0, page_count=1, warnings=[str(e)]
            )

    def _select_best(self, a: ExtractionResult, b: ExtractionResult) -> ExtractionResult:
        return a if a.confidence >= b.confidence else b

    def _score_text(self, text: str) -> float:
        if not text or len(text.strip()) < 20:
            return 0.0
        score = 0.0
        text_lower = text.lower()
        score += min(len(text.strip()) / 500, 0.3)
        digits = sum(c.isdigit() for c in text)
        score += min((digits / max(len(text), 1)) * 3, 0.3)
        keywords = [
            "invoice", "total", "amount", "date", "vendor",
            "quantity", "price", "tax", "bill", "payment",
            "purchase", "order", "po", "gst", "subtotal"
        ]
        hits = sum(1 for kw in keywords if kw in text_lower)
        score += min(hits * 0.05, 0.4)
        return round(min(score, 1.0), 3)
