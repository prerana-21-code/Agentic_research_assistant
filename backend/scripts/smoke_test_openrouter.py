"""Optional manual OpenRouter smoke test (never executed by pytest).

Usage from repository root:
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\smoke_test_openrouter.py
"""

import asyncio
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.core.exceptions import LLMConfigurationError, LLMProviderError
from app.llm.factory import create_llm_provider
from app.schemas.llm import LLMRequest


async def main() -> int:
    """Run a single safe test prompt against OpenRouter using backend/.env."""
    settings = Settings()
    if settings.openrouter_api_key is None:
        print("ERROR: OPENROUTER_API_KEY is not configured in backend/.env.")
        return 1

    try:
        provider = create_llm_provider(settings=settings, provider_name="openrouter")
        request = LLMRequest(
            system_instruction="Respond in one short sentence.",
            prompt="Say hello and confirm you can assist with academic literature reviews.",
            temperature=0.2,
            max_tokens=128,
        )
        response = await provider.generate(request)
    except (LLMConfigurationError, LLMProviderError) as exc:
        print(f"OpenRouter smoke test failed (HTTP {exc.status_code}): {exc.message}")
        return 1

    print("Provider:", response.provider)
    print("Model:   ", response.model)
    print("Finish:  ", response.finish_reason)
    print("Usage:   ", response.usage.model_dump() if response.usage else None)
    print("Text:    ", response.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
