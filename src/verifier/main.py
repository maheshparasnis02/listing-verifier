import logging

from verifier.bedrock_client import BedrockVerifierClient
from verifier.models import ListingDocumentInput

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    sample_input = ListingDocumentInput(
        listing_id="listing-4821",
        listing_description="Cozy downtown cabin with certified wood-burning fireplace "
        + "and active fire safety inspection.",
        extracted_document_text="MUNICIPAL FIRE INSPECTION CERTIFICATE. Status: EXPIRED " +
        "(Valid through 2024-06-01). Property: Downtown Cabin.",
    )

    client = BedrockVerifierClient(model_id="us.amazon.nova-lite-v1:0")
    verdict = client.verify_listing(sample_input)

    print("\n--- VERIFICATION VERDICT ---")
    print(verdict.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
