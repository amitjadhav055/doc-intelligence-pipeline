from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.pipeline import DocumentPipeline
from app.config import settings
import uvicorn
import shutil
import os
import tempfile


pipeline = DocumentPipeline()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[API] Document Intelligence Pipeline ready")
    yield


app = FastAPI(
    title="Document Intelligence Pipeline API",
    description=(
        "OCR + LLM invoice extraction pipeline — "
        "mirrors the architecture used in production for Carpet Court invoice processing"
    ),
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class BatchResponse(BaseModel):
    total_processed: int
    successful: int
    low_confidence: int
    failed: int
    results: list[dict]


@app.get("/")
def root():
    return {
        "message": "Document Intelligence Pipeline API",
        "docs": "/docs",
        "endpoints": {
            "POST /extract": "Upload a single PDF/image and extract invoice fields",
            "POST /extract/batch": "Process all files in the sample_invoices/ directory",
            "GET /health": "Health check"
        }
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": settings.GROQ_MODEL,
        "ocr_libraries": ["PyMuPDF", "pdfplumber", "Tesseract"],
        "confidence_threshold": settings.OCR_CONFIDENCE_THRESHOLD
    }


@app.post("/extract")
async def extract_document(file: UploadFile = File(...)):
    """
    Upload a PDF or image file.
    Returns extracted invoice fields as structured JSON.

    Supported formats: PDF, PNG, JPG, JPEG, TIFF, TXT
    """
    supported = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".txt"}
    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in supported:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Supported: {supported}"
        )

    # Save uploaded file to temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = pipeline.process_file(tmp_path, original_file_name=file.filename)
        from dataclasses import asdict
        return asdict(result)
    finally:
        os.unlink(tmp_path)


@app.post("/extract/batch", response_model=BatchResponse)
def extract_batch():
    """
    Process all files in the data/sample_invoices/ directory.
    Returns summary + individual results.
    """
    results = pipeline.process_directory(settings.DOCS_INPUT_DIR)
    from dataclasses import asdict

    successful = sum(1 for r in results if r.status == "success")
    low_conf = sum(1 for r in results if r.status == "low_confidence")
    failed = sum(1 for r in results if r.status == "failed")

    return BatchResponse(
        total_processed=len(results),
        successful=successful,
        low_confidence=low_conf,
        failed=failed,
        results=[asdict(r) for r in results]
    )


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
