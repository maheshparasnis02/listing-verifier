import logging
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".pdf"}


class TextractClient:
    """Clean wrapper around Amazon Textract synchronous text extraction."""

    def __init__(self, region_name: str = "us-east-1") -> None:
        self.client = boto3.client("textract", region_name=region_name)

    def _parse_line_blocks(self, response: dict) -> str:
        """Extract and join LINE blocks from a Textract response in reading order."""
        blocks = response.get("Blocks", [])
        lines = [
            block["Text"].strip()
            for block in blocks
            if block.get("BlockType") == "LINE" and block.get("Text")
        ]
        extracted_text = "\n".join(lines)
        if not extracted_text:
            raise ValueError("Textract returned no readable LINE blocks from the document.")
        return extracted_text

    def extract_from_file(self, file_path: str | Path) -> str:
        """Read a local image or single-page PDF and extract text via Textract Bytes."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{path.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        document_bytes = path.read_bytes()
        start_time = time.perf_counter()

        try:
            response = self.client.detect_document_text(Document={"Bytes": document_bytes})
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "Unknown")
            logger.error("Textract API error (%s) on %s: %s", error_code, path.name, exc)
            raise

        latency_ms = (time.perf_counter() - start_time) * 1000
        extracted_text = self._parse_line_blocks(response)
        logger.info(
            "Textract local extraction complete | file=%s | latency=%.1fms | chars=%d",
            path.name,
            latency_ms,
            len(extracted_text),
        )
        return extracted_text

    def extract_from_s3(self, bucket: str, key: str) -> str:
        """Extract text from a document stored in S3 using Textract S3Object."""
        start_time = time.perf_counter()

        try:
            response = self.client.detect_document_text(
                Document={"S3Object": {"Bucket": bucket, "Name": key}}
            )
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "Unknown")
            logger.error("Textract S3 error (%s) on s3://%s/%s: %s", error_code, bucket, key, exc)
            raise

        latency_ms = (time.perf_counter() - start_time) * 1000
        extracted_text = self._parse_line_blocks(response)
        logger.info(
            "Textract S3 extraction complete | s3://%s/%s | latency=%.1fms | chars=%d",
            bucket,
            key,
            latency_ms,
            len(extracted_text),
        )
        return extracted_text
