"""
Main CLI Entrypoint for Invoice Extraction.
Extracts structured JSON from sample_invoice.txt using Google Gemini API
and validates output with Pydantic.
"""

import argparse
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

from src.extractor import InvoiceExtractor


class DecimalEncoder(json.JSONEncoder):
    """Helper JSON encoder for Decimal and Date types."""

    def default(self, obj):
        if isinstance(obj, Decimal):
            return float(obj)
        if hasattr(obj, "isoformat"):
            return obj.isoformat()
        return super().default(obj)


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Extract structured invoice JSON using Google Gemini API & Pydantic."
    )
    parser.add_argument(
        "--input",
        "-i",
        default="sample_invoice.txt",
        help="Path to input invoice text file (default: sample_invoice.txt)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="output.json",
        help="Path to save validated JSON output (default: output.json)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="Gemini model name (default: GEMINI_MODEL env var or gemini-2.5-flash)",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file does not exist: {input_path}", file=sys.stderr)
        sys.exit(1)

    print("==================================================")
    print("  Datheon - Task 01: Structured Invoice Extractor ")
    print("==================================================")
    print(f"Reading input invoice: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        invoice_text = f.read()

    # Check for API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("\n[!] Error: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        print("Please copy .env.example to .env and add your valid Gemini API key:", file=sys.stderr)
        print("  cp .env.example .env", file=sys.stderr)
        print("  # Then edit .env to insert your key from https://aistudio.google.com/app/apikey", file=sys.stderr)
        sys.exit(1)

    try:
        extractor = InvoiceExtractor(api_key=api_key, model_name=args.model)
        print(f"Contacting Gemini model: {extractor.model_name}...")

        validated_invoice = extractor.extract(invoice_text)
        print("\n Extraction and Pydantic validation successful!")

        # Convert Pydantic model to dictionary / JSON
        invoice_dict = validated_invoice.model_dump(mode="json")
        json_str = json.dumps(invoice_dict, indent=2, cls=DecimalEncoder)

        print("\n--- Extracted Structured JSON ---")
        print(json_str)
        print("---------------------------------\n")

        # Save to output file
        output_path = Path(args.output)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json_str)

        print(f"Saved validated JSON to: {output_path.resolve()}")

    except Exception as e:
        print(f"\nExtraction failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
