"""The ONE place that creates the chat model.

The brief: "Keep model calls behind one small function so a provider swap
touches one place." Every model call in the project gets its model from
get_model(). To change provider or model, change only this file (or .env).
"""

import os

from dotenv import find_dotenv, load_dotenv
from langchain_aws import ChatBedrockConverse

load_dotenv(find_dotenv())

MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "us.amazon.nova-2-lite-v1:0")
REGION = os.environ.get("AWS_REGION", "us-east-1")


def get_model(**kwargs) -> ChatBedrockConverse:
    """Create the shared Bedrock model; temperature zero reduces run-to-run drift."""
    return ChatBedrockConverse(
        model=MODEL_ID,
        region_name=REGION,
        temperature=0,
        **kwargs,
    )