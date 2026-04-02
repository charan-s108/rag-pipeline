import os
import re
from google import genai
from google.genai.types import GenerateContentConfig, ThinkingConfig


def transform_query(query: str) -> dict:
    """
    HyDE (Hypothetical Document Embeddings): generate a short hypothetical
    passage that would answer the query, then return both for the caller
    to choose which to embed for retrieval.

    Uses one Gemini generation call — free tier compatible.
    """
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    model = os.getenv("GENERATION_MODEL", "gemini-2.5-flash")

    prompt = (
        "Write a concise 2-3 sentence passage that directly answers the question below. "
        "Write as factual prose, as if it came from a reference document. "
        "Do not address the reader or acknowledge the question — just write the passage.\n\n"
        f"Question: {query}\n\nPassage:"
    )

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=GenerateContentConfig(
            max_output_tokens=400,
            temperature=0.2,
            # Disable thinking for this utility call — thinking tokens eat into
            # the output budget on gemini-2.5-flash, leaving too few for the passage.
            thinking_config=ThinkingConfig(thinking_budget=0),
        ),
    )

    hypothetical = response.text.strip()
    # Strip any leading label like "Passage:" the model may echo
    hypothetical = re.sub(r"^Passage:\s*", "", hypothetical, flags=re.IGNORECASE).strip()

    return {
        "original": query,
        "hypothetical": hypothetical,
        "method": "HyDE",
    }
