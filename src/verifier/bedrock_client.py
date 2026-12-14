import logging
import time
from typing import Any

import boto3
from botocore.exceptions import ClientError

from verifier.models import ListingDocumentInput, VerificationVerdict

logger = logging.getLogger(__name__)


class BedrockVerifierClient:
    """Clean wrapper around AWS Bedrock Converse API with strict Pydantic structured outputs."""

    def __init__(
        self,
        model_id: str = "us.amazon.nova-lite-v1:0",
        region_name: str = "us-east-1",
    ) -> None:
        self.model_id = model_id
        self.client = boto3.client("bedrock-runtime", region_name=region_name)

    def _build_tool_config(self) -> dict[str, Any]:
        """Convert the VerificationVerdict Pydantic model into a Bedrock tool schema."""
        schema = VerificationVerdict.model_json_schema()
        return {
            "tools": [
                {
                    "toolSpec": {
                        "name": "submit_verification_verdict",
                        "description": "Submit the structured verification verdict for "
                        "a property listing.",
                        "inputSchema": {"json": schema},
                    }
                }
            ],
            # Force the model to call this specific tool so output always matches our schema
            "toolChoice": {"tool": {"name": "submit_verification_verdict"}},
        }

    def verify_listing(self, payload: ListingDocumentInput) -> VerificationVerdict:
        """Evaluate a listing against its extracted document text using Bedrock Converse."""
        system_prompts = [
            {
                "text": (
                    "You are a strict Trust & Safety compliance verifier for a vacation "
                    "rental platform. "
                    "Compare the host's listing description against the extracted compliance "
                    "document text. "
                    "Flag expired permits, address mismatches, or false amenity claims. "
                    "Always submit your final decision using the submit_verification_verdict tool."
                )
            }
        ]

        user_message = (
            f"Listing ID: {payload.listing_id}\n\n"
            f"--- LISTING DESCRIPTION ---\n{payload.listing_description}\n\n"
            f"--- EXTRACTED DOCUMENT TEXT ---\n{payload.extracted_document_text}"
        )

        start_time = time.perf_counter()

        try:
            response = self.client.converse(
                modelId=self.model_id,
                messages=[{"role": "user", "content": [{"text": user_message}]}],
                system=system_prompts,
                toolConfig=self._build_tool_config(),
                inferenceConfig={"temperature": 0.0, "maxTokens": 1024},
            )
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "Unknown")
            logger.error("Bedrock API error (%s): %s", error_code, exc)
            raise

        latency_ms = (time.perf_counter() - start_time) * 1000
        usage = response.get("usage", {})
        logger.info(
            "Bedrock evaluation complete | model=%s | latency=%.1fms | "
            "input_tokens=%s | output_tokens=%s",
            self.model_id,
            latency_ms,
            usage.get("inputTokens"),
            usage.get("outputTokens"),
        )

        # Extract the structured JSON dictionary from the forced tool call
        content_blocks = response["output"]["message"]["content"]
        for block in content_blocks:
            if "toolUse" in block:
                tool_input = block["toolUse"]["input"]
                return VerificationVerdict.model_validate(tool_input)

        raise ValueError("Bedrock response did not contain the expected structured toolUse output.")
