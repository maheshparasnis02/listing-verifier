import logging
import sys

from verifier.bedrock_client import BedrockVerifierClient
from verifier.models import ListingDocumentInput
from verifier.textract_client import TextractClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    if len(sys.argv) > 1:
        doc_path = sys.argv[1]
        textract = TextractClient()
        extracted_text = textract.extract_from_file(doc_path)
    else:
        extracted_text = (
            "MUNICIPAL FIRE INSPECTION CERTIFICATE. "
            "Status: EXPIRED (Valid through 2024-06-01). Property: Downtown Cabin."
        )

    sample_input = ListingDocumentInput(
        listing_id="listing-4821",
        listing_description=(
            "Cozy downtown cabin with certified wood-burning fireplace "
            "and active fire safety inspection."
        ),
        extracted_document_text=extracted_text,
    )

    bedrock = BedrockVerifierClient(model_id="us.amazon.nova-lite-v1:0")
    verdict = bedrock.verify_listing(sample_input)

    print("\n--- VERIFICATION VERDICT ---")
    print(verdict.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
