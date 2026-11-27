"""
Prompt Templates for Gemini Invoice Information Extraction.
Ensures JSON-only responses adhering strictly to the Pydantic schema.
"""

SYSTEM_INSTRUCTION = (
    "You are an expert financial document parser and invoice extraction assistant. "
    "Your objective is to accurately extract structured invoice data from the provided raw text "
    "and output valid, parseable JSON conforming precisely to the requested schema.\n\n"
    "CRITICAL RULES:\n"
    "1. Output ONLY a single raw JSON object. Do not include markdown code fences (e.g. ```json), explanations, or notes.\n"
    "2. Strict Grounding: Only extract data explicitly present in the invoice text. NEVER invent, hallucinate, or extrapolate facts.\n"
    "3. Missing / Optional Values: If a field (such as customer_name or tax_amount) is missing or not mentioned, set its value to null. Do not use empty strings or placeholder text.\n"
    "4. Formatting:\n"
    "   - invoice_date MUST be in ISO format: YYYY-MM-DD.\n"
    "   - Numeric amounts (quantity, unit_price, total_amount, tax_amount) MUST be numeric (numbers, not strings with currency symbols).\n"
    "   - currency should be the currency code or symbol (e.g., USD, EUR, $).\n"
    "5. Line items: Extract each distinct line item with item_description, quantity, unit_price, and total_amount."
)

SCHEMA_SPECIFICATION = """
{
  "invoice_number": "string (required, e.g. INV-1001)",
  "invoice_date": "string in YYYY-MM-DD format (required, e.g. 2024-05-15)",
  "vendor_name": "string (required, supplier or seller name)",
  "customer_name": "string or null (optional, buyer or client name)",
  "currency": "string (required, default USD)",
  "line_items": [
    {
      "item_description": "string (required, product or service description)",
      "quantity": "number (required, > 0)",
      "unit_price": "number (required, >= 0)",
      "total_amount": "number (required, >= 0)"
    }
  ],
  "tax_amount": "number or null (optional, tax or VAT amount)",
  "total_amount": "number (required, grand total due)"
}
"""


def get_extraction_prompt(invoice_text: str) -> str:
    """
    Builds the parameterized user prompt containing the invoice text and schema requirements.

    Args:
        invoice_text: Raw unstructured invoice text.

    Returns:
        Formatted prompt string for the Gemini model.
    """
    prompt = f"""Extract the structured invoice data from the document text below.

Target JSON Schema:
{SCHEMA_SPECIFICATION}

Rules:
- Return ONLY the JSON object.
- Do NOT wrap in markdown formatting or ```json code blocks.
- Set optional/missing fields to null.
- Do NOT make up or guess any information.

Raw Invoice Text:
----------------------------------------
{invoice_text}
----------------------------------------
JSON Output:"""
    return prompt
