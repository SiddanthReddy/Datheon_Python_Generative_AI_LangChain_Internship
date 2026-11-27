"""
Pydantic Schemas for Invoice Extraction.
Defines strict data models and validation rules for invoice documents.
"""

from datetime import date
from decimal import Decimal
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class LineItem(BaseModel):
    """Schema representing an individual line item on an invoice."""

    item_description: str = Field(
        ...,
        min_length=1,
        description="Description or name of the product or service provided.",
    )
    quantity: Decimal = Field(
        ...,
        gt=0,
        description="Quantity of items purchased. Must be strictly greater than 0.",
    )
    unit_price: Decimal = Field(
        ...,
        ge=0,
        description="Unit price per item. Must be greater than or equal to 0.",
    )
    total_amount: Decimal = Field(
        ...,
        ge=0,
        description="Total amount for this line item (quantity * unit_price).",
    )

    @field_validator("item_description")
    @classmethod
    def clean_description(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("item_description cannot be empty or blank whitespace.")
        return stripped


class InvoiceData(BaseModel):
    """Schema representing the full structured invoice."""

    invoice_number: str = Field(
        ...,
        min_length=1,
        description="Unique identifier for the invoice (e.g., INV-001).",
    )
    invoice_date: date = Field(
        ...,
        description="Date the invoice was issued (YYYY-MM-DD format).",
    )
    vendor_name: str = Field(
        ...,
        min_length=1,
        description="Legal business name of the vendor or supplier issuing the invoice.",
    )
    customer_name: Optional[str] = Field(
        default=None,
        description="Name of the customer or purchasing entity, or null if missing.",
    )
    currency: str = Field(
        default="USD",
        min_length=1,
        max_length=10,
        description="Currency code or symbol (e.g., USD, EUR, INR, $).",
    )
    line_items: List[LineItem] = Field(
        ...,
        min_length=1,
        description="List of purchased line items. Must contain at least one item.",
    )
    tax_amount: Optional[Decimal] = Field(
        default=None,
        ge=0,
        description="Total sales tax or VAT applied, or null if unspecified.",
    )
    total_amount: Decimal = Field(
        ...,
        ge=0,
        description="Total final amount due for the invoice.",
    )

    @field_validator("invoice_number", "vendor_name")
    @classmethod
    def clean_required_strings(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Required string field cannot be blank or whitespace.")
        return stripped

    @field_validator("customer_name")
    @classmethod
    def clean_optional_customer_name(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            stripped = v.strip()
            return stripped if stripped else None
        return None
