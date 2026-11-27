"""
Invoice Extractor Engine using Google GenAI SDK and Pydantic validation.
"""

import json
import os
import re
from typing import Any, Dict, Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from src.prompts import SYSTEM_INSTRUCTION, get_extraction_prompt
from src.schemas import InvoiceData


def clean_json_response(raw_text: str) -> str:
    """
    Cleans model response string, stripping optional markdown fences or whitespace.
    """
    text = raw_text.strip()
    # Strip markdown code blocks if the model returned them despite system prompt
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    return text.strip()


class InvoiceExtractor:
    """
    Handles communication with Google Gemini API, parsing raw text responses,
    and validating against the InvoiceData Pydantic schema.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        """
        Initializes the extractor with API key and configurable model name.
        Reads GEMINI_API_KEY from environment if not explicitly provided.
        """
        load_dotenv()

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please add it to your environment or .env file."
            )

        self.model_name = (
            model_name or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
        )

        # Initialize the official Google Gen AI Client
        self.client = genai.Client(api_key=self.api_key)

    def extract(self, invoice_text: str) -> InvoiceData:
        """
        Runs the full extraction pipeline:
        1. Validates input invoice text.
        2. Calls Gemini with structured system prompt and user prompt.
        3. Parses JSON output.
        4. Validates data with Pydantic.

        Args:
            invoice_text: Raw string content of the invoice.

        Returns:
            Validated InvoiceData instance.
        """
        if not invoice_text or not invoice_text.strip():
            raise ValueError("Invoice text is empty. Cannot extract data.")

        prompt = get_extraction_prompt(invoice_text)

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
        except Exception as e:
            raise RuntimeError(f"Gemini API request failed: {e}") from e

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return self.parse_and_validate(response.text)

    @staticmethod
    def parse_and_validate(raw_json_str: str) -> InvoiceData:
        """
        Parses a JSON string and validates it against InvoiceData schema.
        """
        cleaned = clean_json_response(raw_json_str)

        try:
            data_dict = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse model output as JSON: {e}\nRaw output was:\n{raw_json_str}") from e

        try:
            return InvoiceData.model_validate(data_dict)
        except ValidationError as e:
            raise ValueError(f"Invoice schema validation failed: {e}") from e
