"""
LLM Field Extraction Layer
---------------------------
Takes raw OCR text and uses Groq (Llama 3.3) to extract
structured invoice fields — mirrors the LLM structuring
step in the Carpet Court invoice scanning pipeline.

Returns clean JSON with confidence flags for each field.
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.config import settings
from dataclasses import dataclass
import json
import re


EXTRACTION_PROMPT = """You are a document intelligence system specializing in invoice data extraction.

Extract the following fields from the invoice text below. Return ONLY a valid JSON object — no explanation, no markdown, no extra text.

Required fields:
- vendor_name: string (company name of the seller)
- vendor_address: string (seller address, or null if not found)
- invoice_number: string (invoice/bill number)
- invoice_date: string (date of invoice, in original format)
- due_date: string (payment due date, or null if not found)
- po_number: string (purchase order reference number, or null)
- line_items: array of objects, each with:
    - description: string
    - quantity: number or null
    - unit_price: number or null
    - total: number or null
- subtotal: number or null
- tax_amount: number or null
- tax_rate: string or null (e.g. "18% GST")
- total_amount: number (final invoice total — required)
- currency: string (e.g. "INR", "USD", default "INR" if not specified)
- payment_terms: string or null (e.g. "Net 30")
- notes: string or null (any additional terms or notes)
- confidence: object with keys matching the above fields, each value being "high", "medium", or "low"

Rules:
- If a field is not found, return null (not empty string)
- Numbers should be numeric type, not strings
- Do not guess or infer values not present in the text
- Return ONLY the JSON object, nothing else

Invoice text:
{invoice_text}"""


@dataclass
class ExtractionOutput:
    fields: dict
    raw_llm_output: str
    parse_success: bool
    parse_error: str | None


class LLMExtractor:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model_name=settings.GROQ_MODEL,
            temperature=0.0,     # Zero temp — we want deterministic extraction
            max_tokens=2048,
        )

        self.prompt = ChatPromptTemplate.from_messages([
            ("human", EXTRACTION_PROMPT)
        ])

        self.chain = self.prompt | self.llm | StrOutputParser()

    def extract(self, ocr_text: str) -> ExtractionOutput:
        """
        Run LLM extraction on OCR text.
        Returns structured fields as a dict.
        """
        if not ocr_text or len(ocr_text.strip()) < 10:
            return ExtractionOutput(
                fields={},
                raw_llm_output="",
                parse_success=False,
                parse_error="OCR text too short or empty"
            )

        raw_output = self.chain.invoke({"invoice_text": ocr_text})

        # Parse JSON from LLM output
        fields, success, error = self._parse_json(raw_output)

        return ExtractionOutput(
            fields=fields,
            raw_llm_output=raw_output,
            parse_success=success,
            parse_error=error
        )

    def _parse_json(self, text: str) -> tuple[dict, bool, str | None]:
        """
        Safely parse JSON from LLM output.
        Handles cases where LLM wraps JSON in markdown code blocks.
        """
        # Strip markdown code blocks if present
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

        try:
            parsed = json.loads(text)
            return parsed, True, None
        except json.JSONDecodeError as e:
            # Try to find JSON object within the text
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                    return parsed, True, None
                except json.JSONDecodeError:
                    pass
            return {}, False, f"JSON parse error: {str(e)}"
