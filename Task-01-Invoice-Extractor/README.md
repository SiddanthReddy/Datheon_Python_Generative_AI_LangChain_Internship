# Task 01 – Structured LLM Prompt Pipeline & JSON Extractor

## 1. Project Overview
Task 01 provides a production-grade, modular Python application that extracts structured financial data from unstructured invoice text files using the official **Google Gen AI SDK (Gemini)** and strictly validates and serializes the response using **Pydantic v2**.

---

## 2. Features
- **Prompt Engineering Pipeline**: Parameterized prompt with strict schema specifications and system instructions to ensure deterministic JSON responses.
- **Pydantic Validation**: Robust schema models enforcing data types, positive monetary numbers with `Decimal`, ISO date validation, and required vendor/invoice fields.
- **Null Safety**: Explicit rules preventing hallucinations or invented data; missing optional fields are safely parsed as `null`.
- **Configurable LLM Models**: Supports any Gemini model via environment variables (defaults to `gemini-2.5-flash`).
- **Comprehensive Offline Test Suite**: 12 automated unit tests verifying schema validations, boundary conditions, and response cleaners without requiring a live API key.
- **Automatic Output Persistence**: Displays formatted JSON in the terminal and persists it to `output.json`.

---

## 3. Technologies
- **Python 3.9+**
- **Google GenAI SDK** (`google-genai`)
- **Pydantic v2** (`pydantic`)
- **Python Dotenv** (`python-dotenv`)
- **Pytest** (`pytest`)

---

## 4. Folder Structure
```
Task-01-Invoice-Extractor/
├── .env.example            # Template for environment configuration
├── .gitignore              # Ignores .venv, .env, __pycache__, output.json
├── requirements.txt        # Pinned core dependencies
├── main.py                 # Application CLI entrypoint
├── sample_invoice.txt      # Realistic sample invoice for testing
├── src/
│   ├── __init__.py
│   ├── schemas.py          # Pydantic models (InvoiceData, LineItem)
│   ├── prompts.py          # Parameterized extraction prompts & system instruction
│   └── extractor.py        # Gemini API client & validation pipeline
└── tests/
    ├── __init__.py
    └── test_schemas.py     # Offline unit tests for schemas & validation
```

---

## 5. Installation Instructions

1. **Navigate to Task 01 directory**:
   ```bash
   cd "Task-01-Invoice-Extractor"
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 6. How to Configure Gemini API Key

1. Copy `.env.example` to create your local `.env` file:
   ```bash
   cp .env.example .env
   ```

2. Open `.env` and set your API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
   *(You can obtain a free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).)*

---

## 7. How to Run

Run the default pipeline using the included `sample_invoice.txt`:
```bash
python main.py
```

### Custom Options
You can specify custom input/output paths or model names via CLI flags:
```bash
python main.py --input path/to/my_invoice.txt --output path/to/custom_output.json --model gemini-2.5-flash
```

---

## 8. Example Output (`output.json`)
```json
{
  "invoice_number": "INV-2024-00892",
  "invoice_date": "2024-10-15",
  "vendor_name": "Apex Office Supplies Inc.",
  "customer_name": "Quantum Analytics Corp.",
  "currency": "USD",
  "line_items": [
    {
      "item_description": "Ergonomic Mesh Office Chair",
      "quantity": 4.0,
      "unit_price": 249.5,
      "total_amount": 998.0
    },
    {
      "item_description": "Adjustable Standing Desk (Dual Motor)",
      "quantity": 2.0,
      "unit_price": 499.0,
      "total_amount": 998.0
    },
    {
      "item_description": "Wireless Ergonomic Keyboard",
      "quantity": 5.0,
      "unit_price": 59.0,
      "total_amount": 295.0
    },
    {
      "item_description": "USB-C Multiport Docking Station",
      "quantity": 3.0,
      "unit_price": 89.0,
      "total_amount": 267.0
    }
  ],
  "tax_amount": 217.43,
  "total_amount": 2775.43
}
```

---

## 9. How to Run Tests

The test suite runs completely offline without requiring an active Gemini API key:
```bash
pytest tests/ -v
```
