# Listing & Document Verification Engine (`listing-verifier`)

An Applied AI compliance and verification pipeline built in Python using **AWS Bedrock (Converse API)**, **Amazon Textract**, and **Pydantic v2** to validate property listing descriptions against supporting safety and compliance documents.

## Architecture

```text
[Listing Text + Document] ──► [Amazon Textract (OCR)] ──► [AWS Bedrock Converse API] ──► [Pydantic Verdict JSON]
```

* **`src/verifier/models.py`**: Strict Pydantic v2 input and output schemas (`ListingDocumentInput`, `VerificationVerdict`).
* **`src/verifier/bedrock_client.py`**: Wrapper around `boto3` `bedrock-runtime` using forced Tool Use (`toolConfig`) to guarantee structured JSON outputs, along with latency and token telemetry.
* **`src/verifier/main.py`**: Local CLI entry point for end-to-end verification.

## Prerequisites

* Python 3.12+
* `uv` package manager installed
* AWS credentials configured locally (`aws configure` or environment variables) with IAM permissions for `bedrock:InvokeModel` and `textract:DetectDocumentText`
* Model access enabled in AWS Bedrock (`us-east-1`) for **Amazon Nova Lite** (`us.amazon.nova-lite-v1:0`) or **Claude 3.5 Haiku**

## Local Setup

1. **Sync dependencies and create the virtual environment:**
   ```bash
   uv sync
   ```

2. **Run the verification pipeline:**
   ```bash
   uv run python src/verifier/main.py
   ```

3. **Run unit tests and linter:**
   ```bash
   uv run pytest
   uv run ruff format .
   uv run ruff check .
   ```
