"""Optional Gemini code generation isolated from the existing analytics flow."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def generate_code(request: str, language: str) -> str:
    """Generate code for the editor without receiving GitHub credentials."""
    if not request or not request.strip():
        raise ValueError("Describe the code you want to generate.")
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("The google-genai package is required for code generation.") from exc

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        contents=(
            f"Generate only the requested {language} code. Do not include markdown fences.\n"
            f"Request: {request.strip()}"
        ),
        config=types.GenerateContentConfig(temperature=0.2),
    )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Gemini returned no generated code.")
    return text.strip()
