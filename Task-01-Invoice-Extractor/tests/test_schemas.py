"""
Unit and schema validation tests for Invoice Extractor.
Tests run completely offline without requiring a live Gemini API key.
"""

import json
from datetime import date
from decimal import Decimal
import pytest
from pydantic import ValidationError

from src.extractor import InvoiceExtractor, clean_json_response
from src.schemas import InvoiceData, LineItem
from src.prompts import get_extraction_prompt, SYSTEM_INSTRUCTION


@pytest.fixture
def valid_invoice_payload():
    """Provides a valid invoice dictionary for testing."""
    return {
        "invoice_number": "INV-2024-001",
        "invoice_date": "2024-10-15",
        "vendor_name": "Apex Office Supplies Inc.",
        "customer_name": "Quantum Analytics Corp.",
        "currency": "USD",
        "line_items": [
            {
                "item_description": "Ergonomic Mesh Office Chair",
                "quantity": 4,
                "unit_price": 249.50,
                "total_amount": 998.00,
            },
            {
                "item_description": "Adjustable Standing Desk",
                "quantity": 2,
                "unit_price": 499.00,
                "total_amount": 998.00,
            },
        ],
        "tax_amount": 217.43,
        "total_amount": 2213.43,
    }


# ==========================================
# Schema Validation Tests
# ==========================================

def test_valid_invoice_schema(valid_invoice_payload):
    """Tests that a properly formatted payload passes validation and preserves types."""
    invoice = InvoiceData.model_validate(valid_invoice_payload)

    assert invoice.invoice_number == "INV-2024-001"
    assert invoice.invoice_date == date(2024, 10, 15)
    assert invoice.vendor_name == "Apex Office Supplies Inc."
    assert invoice.customer_name == "Quantum Analytics Corp."
    assert invoice.currency == "USD"
    assert len(invoice.line_items) == 2
    assert isinstance(invoice.total_amount, Decimal)
    assert invoice.total_amount == Decimal("2213.43")
    assert invoice.tax_amount == Decimal("217.43")


def test_optional_fields_as_none(valid_invoice_payload):
    """Tests that optional fields default to None / null without error."""
    valid_invoice_payload["customer_name"] = None
    valid_invoice_payload["tax_amount"] = None

    invoice = InvoiceData.model_validate(valid_invoice_payload)
    assert invoice.customer_name is None
    assert invoice.tax_amount is None


def test_missing_required_field_raises_validation_error(valid_invoice_payload):
    """Tests that omitting a required field like invoice_number raises ValidationError."""
    del valid_invoice_payload["invoice_number"]

    with pytest.raises(ValidationError) as exc_info:
        InvoiceData.model_validate(valid_invoice_payload)

    errors = exc_info.value.errors()
    assert any(err["loc"] == ("invoice_number",) for err in errors)


def test_missing_vendor_name_raises_validation_error(valid_invoice_payload):
    """Tests that missing vendor_name fails validation."""
    valid_invoice_payload["vendor_name"] = ""

    with pytest.raises(ValidationError):
        InvoiceData.model_validate(valid_invoice_payload)


def test_invalid_date_format_raises_validation_error(valid_invoice_payload):
    """Tests that an invalid date string format is rejected."""
    valid_invoice_payload["invoice_date"] = "not-a-valid-date"

    with pytest.raises(ValidationError):
        InvoiceData.model_validate(valid_invoice_payload)


def test_empty_line_items_raises_validation_error(valid_invoice_payload):
    """Tests that an invoice with zero line items is rejected."""
    valid_invoice_payload["line_items"] = []

    with pytest.raises(ValidationError):
        InvoiceData.model_validate(valid_invoice_payload)


def test_negative_quantity_raises_validation_error(valid_invoice_payload):
    """Tests that negative or zero quantity on a line item is rejected."""
    valid_invoice_payload["line_items"][0]["quantity"] = 0

    with pytest.raises(ValidationError):
        InvoiceData.model_validate(valid_invoice_payload)


def test_negative_total_amount_raises_validation_error(valid_invoice_payload):
    """Tests that negative monetary amounts are rejected."""
    valid_invoice_payload["total_amount"] = -50.0

    with pytest.raises(ValidationError):
        InvoiceData.model_validate(valid_invoice_payload)


# ==========================================
# Parsing & String Cleaning Tests
# ==========================================

def test_clean_json_response_markdown_strip():
    """Tests stripping markdown fences from LLM responses."""
    fenced_json = """```json
    {
      \"invoice_number\": \"INV-100\"
    }
    ```"""
    cleaned = clean_json_response(fenced_json)
    assert cleaned.startswith("{")
    assert cleaned.endswith("}")


def test_parse_and_validate_offline(valid_invoice_payload):
    """Tests parse_and_validate parses valid JSON strings into InvoiceData."""
    json_string = json.dumps(valid_invoice_payload)
    invoice = InvoiceExtractor.parse_and_validate(json_string)
    assert invoice.invoice_number == "INV-2024-001"


def test_parse_and_validate_malformed_json():
    """Tests that invalid JSON raises ValueError."""
    malformed_json = "{ invalid json string }"
    with pytest.raises(ValueError, match="Failed to parse model output as JSON"):
        InvoiceExtractor.parse_and_validate(malformed_json)


def test_prompt_generation():
    """Verifies prompt template construction."""
    sample_text = "Invoice from Acme Co for $100"
    prompt = get_extraction_prompt(sample_text)

    assert sample_text in prompt
    assert "Target JSON Schema" in prompt
    assert len(SYSTEM_INSTRUCTION) > 50
