"""
Document Intelligence Pipeline
--------------------------------
Orchestrates the full pipeline:
File → OCR Extraction → LLM Structuring → JSON Output

Mirrors the production flow:
email attachment → OCI bucket → OCR → LLM → structured data → display
"""

import os
import json
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict

from app.ocr_extractor import OCRExtractor, ExtractionResult
from app.llm_extractor import LLMExtractor, ExtractionOutput
from app.config import settings


@dataclass
class PipelineResult:
    file_name: str
    file_path: str
    status: str                    # "success" | "low_confidence" | "failed"
    ocr_method: str
    ocr_confidence: float
    extracted_fields: dict
    parse_success: bool
    warnings: list[str]
    processing_time_ms: int
    timestamp: str


class DocumentPipeline:
    def __init__(self):
        self.ocr = OCRExtractor()
        self.llm = LLMExtractor()
        os.makedirs(settings.OUTPUTS_DIR, exist_ok=True)

    def process_file(self, file_path: str, original_file_name: str = None) -> PipelineResult:
        """
        Process a single document through the full pipeline.
        Stage 1: OCR extraction
        Stage 2: LLM field structuring
        Stage 3: Output + save JSON
        """
        start = datetime.now()
        file_name = original_file_name or os.path.basename(file_path)
        warnings = []

        # ── Stage 1: OCR ─────────────────────────────────────────────
        try:
            ocr_result: ExtractionResult = self.ocr.extract(file_path)
            warnings.extend(ocr_result.warnings)
        except Exception as e:
            return self._failed_result(
                file_name, file_path, f"OCR failed: {str(e)}", start
            )

        if not ocr_result.text:
            return self._failed_result(
                file_name, file_path, "OCR produced no text", start
            )

        # ── Stage 2: LLM Extraction ───────────────────────────────────
        try:
            llm_result: ExtractionOutput = self.llm.extract(ocr_result.text)
        except Exception as e:
            return self._failed_result(
                file_name, file_path, f"LLM extraction failed: {str(e)}", start
            )

        if not llm_result.parse_success:
            warnings.append(f"LLM JSON parse failed: {llm_result.parse_error}")

        # ── Stage 3: Determine status ─────────────────────────────────
        if ocr_result.confidence < settings.OCR_CONFIDENCE_THRESHOLD:
            status = "low_confidence"
            warnings.append(
                f"OCR confidence {ocr_result.confidence:.2f} below threshold "
                f"{settings.OCR_CONFIDENCE_THRESHOLD}. Manual review recommended."
            )
        elif not llm_result.parse_success:
            status = "low_confidence"
        else:
            status = "success"

        elapsed = int((datetime.now() - start).total_seconds() * 1000)

        result = PipelineResult(
            file_name=file_name,
            file_path=file_path,
            status=status,
            ocr_method=ocr_result.method.value,
            ocr_confidence=ocr_result.confidence,
            extracted_fields=llm_result.fields,
            parse_success=llm_result.parse_success,
            warnings=warnings,
            processing_time_ms=elapsed,
            timestamp=datetime.now().isoformat()
        )

        # Save JSON output
        self._save_output(result)
        return result

    def process_directory(self, dir_path: str) -> list[PipelineResult]:
        """Process all supported files in a directory."""
        supported = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".txt"}
        results = []

        files = [
            f for f in Path(dir_path).iterdir()
            if f.suffix.lower() in supported
        ]

        print(f"[Pipeline] Found {len(files)} files to process")

        for i, file_path in enumerate(files, 1):
            print(f"[Pipeline] Processing {i}/{len(files)}: {file_path.name}")
            result = self.process_file(str(file_path))
            results.append(result)
            print(f"  → Status: {result.status} | "
                  f"OCR: {result.ocr_method} ({result.ocr_confidence:.2f}) | "
                  f"Time: {result.processing_time_ms}ms")
            if result.warnings:
                for w in result.warnings:
                    print(f"  ⚠ {w}")

        return results

    def _save_output(self, result: PipelineResult):
        """Save extracted fields as JSON to outputs directory."""
        out_name = os.path.splitext(result.file_name)[0] + "_extracted.json"
        out_path = os.path.join(settings.OUTPUTS_DIR, out_name)
        with open(out_path, "w") as f:
            json.dump(asdict(result), f, indent=2)

    def _failed_result(
        self, file_name: str, file_path: str, error: str, start: datetime
    ) -> PipelineResult:
        elapsed = int((datetime.now() - start).total_seconds() * 1000)
        return PipelineResult(
            file_name=file_name,
            file_path=file_path,
            status="failed",
            ocr_method="none",
            ocr_confidence=0.0,
            extracted_fields={},
            parse_success=False,
            warnings=[error],
            processing_time_ms=elapsed,
            timestamp=datetime.now().isoformat()
        )
