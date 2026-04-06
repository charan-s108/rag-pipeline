import os
import json
import re
import google.generativeai as genai

def evaluate(query: str, response: str, chunks: list) -> dict:
    """
    Gemini-Native Evaluation (Replaces RAGAS).
    Provides strict scoring for Relevance, Groundedness, and Context Precision.
    """
    try:
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        model = genai.GenerativeModel(os.environ.get("GENERATION_MODEL", "gemini-2.0-flash"))

        # Format chunks for the LLM to see which is which
        formatted_chunks = ""
        for i, c in enumerate(chunks):
            formatted_chunks += f"\n[Chunk {i+1}]: {c.get('text', '')}\n"
        
        prompt = f"""
        Act as a Strict RAG Quality Auditor.
        
        QUERY: {query}
        RESPONSE: {response}
        CONTEXT CHUNKS:
        {formatted_chunks}

        EVALUATION STEPS:
        1. Answer Relevance: Does the response directly address the user's question?
        2. Groundedness: Is every claim in the response supported by at least one context chunk?
        3. Context Precision: Which chunks were TRULY necessary to generate this specific response? 
           Be strict. If a chunk mentions the topic but wasn't used in the answer, it is NOT relevant.

        Return ONLY a JSON object:
        {{
            "answer_relevance": <0.0-1.0>,
            "groundedness": <0.0-1.0>,
            "context_relevance": <0.0-1.0>,
            "per_chunk_relevance": [<0 or 1 for each chunk>]
        }}
        """

        res = model.generate_content(prompt)
        raw_text = res.text.strip()

        # Robust JSON extraction
        match = re.search(r'\{.*\}', raw_text, re.DOTALL)
        if match:
            scores = json.loads(match.group())
        else:
            raise ValueError("Invalid Judge Response")

        ar = float(scores.get('answer_relevance', 0))
        cp = float(scores.get('context_relevance', 0))
        fa = float(scores.get('groundedness', 0))
        # This list should match the number of chunks sent
        chunk_bits = scores.get('per_chunk_relevance', [1] * len(chunks))

        avg = round((ar + cp + fa) / 3, 3)

        return {
            "answer_relevance": ar,
            "context_relevance": cp,
            "groundedness": fa,
            "ragas_score": avg, # Keep key for backend compatibility
            "context_relevance_per_chunk": chunk_bits,
            "metric_names": {
                "answer_relevance": "Answer Relevancy (Gemini)",
                "context_relevance": "Context Precision (Gemini)",
                "groundedness": "Faithfulness (Gemini)",
            },
        }

    except Exception as e:
        return {"error": str(e), "ragas_score": 0.0}