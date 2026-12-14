from pydantic import BaseModel, Field


class ListingDocumentInput(BaseModel):
    """Input payload representing a host's listing description and extracted document text."""

    listing_id: str = Field(..., description="Unique identifier for the property listing")
    listing_description: str = Field(..., min_length=10, description="Public host listing text")
    extracted_document_text: str = Field(
        ..., min_length=5, description="Raw text extracted from safety permit or ID via Textract"
    )


class VerificationVerdict(BaseModel):
    """Strict structured output returned by the Bedrock verification model."""

    is_valid: bool = Field(
        ..., description="True if the document passes all safety and consistency checks"
    )
    confidence_score: float = Field(
        ..., ge=0.0, le=1.0, description="Model confidence score between 0.0 and 1.0"
    )
    issues_found: list[str] = Field(
        default_factory=list,
        description="List of specific discrepancies, expired dates, or missing safety items",
    )
    reasoning: str = Field(
        ..., description="Concise explanation supporting the final verification decision"
    )
