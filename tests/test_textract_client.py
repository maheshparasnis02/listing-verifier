from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from verifier.textract_client import TextractClient


@patch("verifier.textract_client.boto3.client")
def test_extract_from_file_joins_line_blocks(mock_boto_client: MagicMock, tmp_path: Path) -> None:
    """Ensure only LINE blocks are joined and WORD/PAGE blocks are ignored."""
    sample_doc = tmp_path / "fire_permit.png"
    sample_doc.write_bytes(b"fake-png-binary-content")

    mock_textract = MagicMock()
    mock_boto_client.return_value = mock_textract
    mock_textract.detect_document_text.return_value = {
        "Blocks": [
            {"BlockType": "PAGE"},
            {"BlockType": "LINE", "Text": "CITY FIRE INSPECTION CERTIFICATE"},
            {"BlockType": "WORD", "Text": "CITY"},
            {"BlockType": "LINE", "Text": "Status: ACTIVE through 2027-12-31"},
        ]
    }

    client = TextractClient()
    result = client.extract_from_file(sample_doc)

    assert result == "CITY FIRE INSPECTION CERTIFICATE\nStatus: ACTIVE through 2027-12-31"
    mock_textract.detect_document_text.assert_called_once_with(
        Document={"Bytes": b"fake-png-binary-content"}
    )


@patch("verifier.textract_client.boto3.client")
def test_extract_from_file_raises_on_missing_file(mock_boto_client: MagicMock) -> None:
    """Ensure FileNotFoundError is raised before making an AWS API call."""
    client = TextractClient()
    with pytest.raises(FileNotFoundError):
        client.extract_from_file("/nonexistent/path/permit.pdf")


@patch("verifier.textract_client.boto3.client")
def test_extract_from_file_raises_on_unsupported_extension(
    mock_boto_client: MagicMock, tmp_path: Path
) -> None:
    """Ensure unsupported extensions fail fast locally."""
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("plain text")

    client = TextractClient()
    with pytest.raises(ValueError, match="Unsupported file type"):
        client.extract_from_file(bad_file)


@patch("verifier.textract_client.boto3.client")
def test_extract_from_s3_raises_on_empty_blocks(mock_boto_client: MagicMock) -> None:
    """Ensure ValueError is raised when Textract finds no readable text."""
    mock_textract = MagicMock()
    mock_boto_client.return_value = mock_textract
    mock_textract.detect_document_text.return_value = {"Blocks": [{"BlockType": "PAGE"}]}

    client = TextractClient()
    with pytest.raises(ValueError, match="no readable LINE blocks"):
        client.extract_from_s3(bucket="my-bucket", key="blank_scan.pdf")


@patch("verifier.textract_client.boto3.client")
def test_extract_from_s3_propagates_client_error(mock_boto_client: MagicMock) -> None:
    """Ensure AWS ClientError exceptions are logged and propagated."""
    mock_textract = MagicMock()
    mock_boto_client.return_value = mock_textract
    mock_textract.detect_document_text.side_effect = ClientError(
        error_response={
            "Error": {"Code": "UnsupportedDocumentException", "Message": "Invalid PDF"}
        },
        operation_name="DetectDocumentText",
    )

    client = TextractClient()
    with pytest.raises(ClientError):
        client.extract_from_s3(bucket="my-bucket", key="corrupt.pdf")
