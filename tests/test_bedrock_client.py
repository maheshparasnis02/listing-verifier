from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError
from pydantic import ValidationError

from verifier.bedrock_client import BedrockVerifierClient
from verifier.models import ListingDocumentInput, VerificationVerdict


@pytest.fixture
def sample_input() -> ListingDocumentInput:
    return ListingDocumentInput(
        listing_id="listing-101",
        listing_description="Modern apartment with verified smoke detectors and city permit.",
        extracted_document_text="CITY SHORT-TERM RENTAL PERMIT #9921. Status: ACTIVE.",
    )


@patch("verifier.bedrock_client.boto3.client")
def test_verify_listing_returns_valid_verdict(
    mock_boto_client: MagicMock, sample_input: ListingDocumentInput
) -> None:
    """Ensure a properly structured toolUse response parses into VerificationVerdict."""
    mock_runtime = MagicMock()
    mock_boto_client.return_value = mock_runtime

    mock_runtime.converse.return_value = {
        "output": {
            "message": {
                "content": [
                    {
                        "toolUse": {
                            "name": "submit_verification_verdict",
                            "input": {
                                "is_valid": True,
                                "confidence_score": 0.96,
                                "issues_found": [],
                                "reasoning": "Permit #9921 is active and matches listing claims.",
                            },
                        }
                    }
                ]
            }
        },
        "usage": {"inputTokens": 120, "outputTokens": 45},
    }

    client = BedrockVerifierClient()
    verdict = client.verify_listing(sample_input)

    assert isinstance(verdict, VerificationVerdict)
    assert verdict.is_valid is True
    assert verdict.confidence_score == 0.96
    assert verdict.issues_found == []
    mock_runtime.converse.assert_called_once()


@patch("verifier.bedrock_client.boto3.client")
def test_verify_listing_raises_on_invalid_schema(
    mock_boto_client: MagicMock, sample_input: ListingDocumentInput
) -> None:
    """Ensure Pydantic raises ValidationError if the model returns out-of-bounds data."""
    mock_runtime = MagicMock()
    mock_boto_client.return_value = mock_runtime

    mock_runtime.converse.return_value = {
        "output": {
            "message": {
                "content": [
                    {
                        "toolUse": {
                            "name": "submit_verification_verdict",
                            "input": {
                                "is_valid": True,
                                "confidence_score": 1.5,  # Invalid: exceeds max 1.0
                                "issues_found": [],
                                "reasoning": "Valid.",
                            },
                        }
                    }
                ]
            }
        }
    }

    client = BedrockVerifierClient()
    with pytest.raises(ValidationError):
        client.verify_listing(sample_input)


@patch("verifier.bedrock_client.boto3.client")
def test_verify_listing_propagates_aws_client_error(
    mock_boto_client: MagicMock, sample_input: ListingDocumentInput
) -> None:
    """Ensure AWS throttling or permission errors are logged and re-raised."""
    mock_runtime = MagicMock()
    mock_boto_client.return_value = mock_runtime

    mock_runtime.converse.side_effect = ClientError(
        error_response={"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}},
        operation_name="Converse",
    )

    client = BedrockVerifierClient()
    with pytest.raises(ClientError):
        client.verify_listing(sample_input)
