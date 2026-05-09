"""
Standalone pipeline runner.
Processes all files in data/sample_invoices/ without starting the API.

Usage:
    python run_pipeline.py
    python run_pipeline.py --file data/sample_invoices/invoice_001.pdf
"""

import argparse
import json
from dataclasses import asdict
from app.pipeline import DocumentPipeline
from app.config import settings


def main():
    parser = argparse.ArgumentParser(description="Document Intelligence Pipeline")
    parser.add_argument(
        "--file", type=str, default=None,
        help="Path to a single file. If not provided, processes all files in DOCS_INPUT_DIR."
    )
    args = parser.parse_args()

    pipeline = DocumentPipeline()

    if args.file:
        print(f"\nProcessing single file: {args.file}")
        result = pipeline.process_file(args.file)
        print(json.dumps(asdict(result), indent=2))
    else:
        print(f"\nProcessing all files in: {settings.DOCS_INPUT_DIR}")
        results = pipeline.process_directory(settings.DOCS_INPUT_DIR)

        print(f"\n{'='*50}")
        print(f"PIPELINE SUMMARY")
        print(f"{'='*50}")
        print(f"Total processed : {len(results)}")
        print(f"Successful       : {sum(1 for r in results if r.status == 'success')}")
        print(f"Low confidence   : {sum(1 for r in results if r.status == 'low_confidence')}")
        print(f"Failed           : {sum(1 for r in results if r.status == 'failed')}")
        print(f"\nJSON outputs saved to: {settings.OUTPUTS_DIR}/")


if __name__ == "__main__":
    main()
