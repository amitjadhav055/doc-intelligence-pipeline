# Document Intelligence Pipeline

An **OCR + LLM document processing pipeline** that extracts structured data from invoices and financial documents — PDFs, scanned images, and digital documents.

Built with **PyMuPDF + pdfplumber + Tesseract + Groq (Llama 3.3) + FastAPI**.

> This project mirrors the architecture I built in production for Carpet Court, where the pipeline processed **200,000+ invoices in 6 months** — automating what was previously a fully manual data entry process. That system uses OCI-hosted LLMs and runs on Oracle Cloud Infrastructure. This demo uses Groq and runs locally to keep it fully open and free.

---

## Architecture

```
Document (PDF / Image)
        │
        ▼
┌───────────────────────────┐
│      OCR Layer            │
│                           │
│  1. PyMuPDF (primary)     │  ← native digital PDFs
│  2. pdfplumber (primary)  │  ← structured/table PDFs
│  3. Tesseract (fallback)  │  ← scanned / image PDFs
│                           │
│  Confidence scoring →     │
│  best result selected     │
└────────────┬──────────────┘
             │ Raw text
             ▼
┌───────────────────────────┐
│    LLM Extraction Layer   │
│                           │
│  Groq Llama 3.3           │
│  Structured prompt →      │
│  JSON field extraction    │
│                           │
│  Fields: vendor, invoice# │
│  date, line items, total, │
│  tax, PO number, terms... │
└────────────┬──────────────┘
             │ Structured JSON
             ▼
┌───────────────────────────┐
│    Output / API Layer     │
│                           │
│  FastAPI endpoints        │
│  JSON saved to outputs/   │
│  Confidence flags per     │
│  field                    │
└───────────────────────────┘
```

---

## Key Design Decisions

**Three-library OCR strategy**
No single OCR library handles all real-world invoice formats perfectly:
- **PyMuPDF** — fastest, highest quality for native digital PDFs
- **pdfplumber** — better at extracting structured tables and multi-column layouts
- **Tesseract** — handles scanned documents and image-based PDFs

The pipeline runs PyMuPDF and pdfplumber in parallel, scores both outputs, selects the best result, and only falls back to Tesseract if confidence is below threshold. This mirrors the production approach used for Carpet Court.

**Confidence scoring**
Each OCR result is scored on: text length, numeric content ratio, and invoice-specific keyword presence. Scores below `OCR_CONFIDENCE_THRESHOLD` (default: 0.6) are flagged for manual review rather than pushed through. This keeps accuracy high without discarding edge cases — the system knows when to ask for help.

**Zero-temperature LLM extraction**
Invoice field extraction needs to be deterministic. `temperature=0.0` eliminates LLM randomness for factual extraction tasks.

**Separation of OCR and LLM layers**
The OCR extractor and LLM extractor are fully independent modules. You can swap Groq for any other LLM, or add a new OCR library, without touching the other layer. The pipeline orchestrator coordinates them.

---

## Project Structure

```
doc-intelligence-pipeline/
├── app/
│   ├── main.py            # FastAPI app — /extract, /extract/batch, /health
│   ├── pipeline.py        # Orchestrator — coordinates OCR → LLM → output
│   ├── ocr_extractor.py   # Multi-library OCR with confidence scoring
│   ├── llm_extractor.py   # Groq LLM field extraction with JSON parsing
│   └── config.py          # Settings via pydantic-settings + .env
├── data/
│   ├── sample_invoices/   # Drop your PDF/image invoices here
│   └── outputs/           # Extracted JSON files saved here
├── run_pipeline.py        # Standalone runner (no API needed)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

### Prerequisites
Tesseract must be installed on your system:
```bash
# Windows (via Chocolatey)
choco install tesseract

# Ubuntu/Debian
sudo apt install tesseract-ocr

# macOS
brew install tesseract
```

### Setup

```bash
git clone https://github.com/amitjadhav055/doc-intelligence-pipeline.git
cd doc-intelligence-pipeline

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Add your Groq API key to .env (free at console.groq.com)
```

### Run the API

```bash
uvicorn app.main:app --reload
```

API docs available at `http://localhost:8000/docs`

### Upload a document

```bash
curl -X POST http://localhost:8000/extract \
  -F "file=@data/sample_invoices/invoice_001.txt"
```

### Run standalone pipeline (no API)

```bash
# Process all files in data/sample_invoices/
python run_pipeline.py

# Process a single file
python run_pipeline.py --file data/sample_invoices/invoice_001.txt
```

---

## Example Output

```json
{
  "file_name": "invoice_001.txt",
  "status": "success",
  "ocr_method": "pymupdf",
  "ocr_confidence": 0.87,
  "extracted_fields": {
    "vendor_name": "TechSupplies India Pvt. Ltd.",
    "invoice_number": "TSI-2025-00891",
    "invoice_date": "15 July 2025",
    "due_date": "14 August 2025",
    "po_number": "PO-2025-4421",
    "line_items": [
      {
        "description": "Laptop - Dell Latitude 5540",
        "quantity": 3,
        "unit_price": 72500.0,
        "total": 217500.0
      }
    ],
    "subtotal": 330200.0,
    "tax_amount": 59436.0,
    "tax_rate": "18% GST",
    "total_amount": 389636.0,
    "currency": "INR",
    "payment_terms": "Net 30",
    "confidence": {
      "vendor_name": "high",
      "invoice_number": "high",
      "total_amount": "high",
      "po_number": "high"
    }
  },
  "parse_success": true,
  "warnings": [],
  "processing_time_ms": 1842
}
```

---

## Adding Your Own Documents

Drop PDF or image files into `data/sample_invoices/` and run:
```bash
python run_pipeline.py
```

Extracted JSON files are saved to `data/outputs/`.

---

## Production Differences

| This demo | Production system (Carpet Court) |
|---|---|
| Groq Llama 3.3 | OCI-hosted LLMs (Meta, Gemini, Cohere) |
| Local file input | Email inbox monitoring → OCI Object Storage |
| JSON saved locally | Structured data pushed to VBCS interface |
| Single-machine | Oracle Cloud Infrastructure (OCI) |
| .txt test files | Real vendor PDF invoices |
| Manual trigger | Fully automated event-driven pipeline |

The OCR strategy, confidence scoring, LLM prompting, and JSON extraction logic are identical.

---

## Author

**Amit Jadhav** — AI Engineer
[LinkedIn](https://linkedin.com/in/amitjadhav01) · [Portfolio](https://amitjadhav01-portfolio.vercel.app) · [GitHub](https://github.com/amitjadhav055)
