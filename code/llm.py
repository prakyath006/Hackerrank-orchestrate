"""
LLM abstraction layer — supports Groq, OpenAI, Anthropic, and Google Gemini.
Auto-detects available provider from environment variables.
"""

import json
import re
import logging
from typing import Optional

from config import (
    OPENROUTER_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY,
    OPENROUTER_MODEL, GROQ_MODEL, OPENAI_MODEL, ANTHROPIC_MODEL, GOOGLE_MODEL,
    LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_SEED,
)

logger = logging.getLogger(__name__)


class LLMClient:
    """Unified LLM client with multi-provider support."""

    def __init__(self):
        self.provider = None
        self.client = None
        self.model = None
        self._init_provider()

    def _init_provider(self):
        """Auto-detect and initialize the first available LLM provider."""
        if OPENROUTER_API_KEY:
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=OPENROUTER_API_KEY,
                    base_url="https://openrouter.ai/api/v1",
                )
                self.provider = "openrouter"
                self.model = OPENROUTER_MODEL
                logger.info(f"Using OpenRouter provider with model: {self.model}")
                return
            except ImportError:
                logger.warning("OpenRouter API key found but openai package not installed.")

        if GROQ_API_KEY:
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=GROQ_API_KEY,
                    base_url="https://api.groq.com/openai/v1",
                    max_retries=0,  # We handle retries ourselves
                )
                self.provider = "groq"
                self.model = GROQ_MODEL
                logger.info(f"Using Groq provider with model: {self.model}")
                return
            except ImportError:
                logger.warning("Groq API key found but openai package not installed.")

        if OPENAI_API_KEY:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=OPENAI_API_KEY)
                self.provider = "openai"
                self.model = OPENAI_MODEL
                logger.info(f"Using OpenAI provider with model: {self.model}")
                return
            except ImportError:
                logger.warning("OpenAI API key found but openai package not installed.")

        if ANTHROPIC_API_KEY:
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
                self.provider = "anthropic"
                self.model = ANTHROPIC_MODEL
                logger.info(f"Using Anthropic provider with model: {self.model}")
                return
            except ImportError:
                logger.warning("Anthropic API key found but anthropic package not installed.")

        if GOOGLE_API_KEY:
            try:
                from google import genai
                self.client = genai.Client(api_key=GOOGLE_API_KEY)
                self.provider = "google"
                self.model = GOOGLE_MODEL
                logger.info(f"Using Google Gemini provider with model: {self.model}")
                return
            except ImportError:
                logger.warning("Google API key found but google-genai package not installed.")

        raise RuntimeError(
            "No LLM provider configured. Set one of: "
            "GROQ_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY in your .env file."
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Generate a completion from the LLM.

        Args:
            system_prompt: System-level instructions.
            user_prompt: The user's message / query.

        Returns:
            The LLM's response text.
        """
        if self.provider in ("openai", "groq", "openrouter"):
            return self._generate_openai(system_prompt, user_prompt)
        elif self.provider == "anthropic":
            return self._generate_anthropic(system_prompt, user_prompt)
        elif self.provider == "google":
            return self._generate_google(system_prompt, user_prompt)
        else:
            raise RuntimeError(f"Unknown provider: {self.provider}")

    def _generate_openai(self, system_prompt: str, user_prompt: str) -> str:
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": LLM_TEMPERATURE,
            "max_tokens": LLM_MAX_TOKENS,
        }
        
        # OpenRouter's free tier might not support structured output formats
        if self.provider in ("openai", "groq"):
            kwargs["response_format"] = {"type": "json_object"}
            
        # Only pass seed for native OpenAI
        if self.provider == "openai":
            kwargs["seed"] = LLM_SEED
            
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

    def _generate_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.content[0].text

    def _generate_google(self, system_prompt: str, user_prompt: str) -> str:
        from google.genai import types
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=LLM_TEMPERATURE,
                max_output_tokens=LLM_MAX_TOKENS,
                seed=LLM_SEED,
                response_mime_type="application/json",
            ),
        )
        return response.text

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        """
        Generate a completion and parse it as JSON.
        Includes retry logic for rate limits and malformed responses.
        """
        import time
        
        # Rate limit: Groq free tier ~30 RPM
        if self.provider == "groq":
            time.sleep(3)
        # To avoid hitting Gemini's 5 RPM free tier limit
        if self.provider == "google":
            time.sleep(12.5)
            
        max_retries = 4
        base_delay = 15  # seconds — give rate limits time to reset
        
        for attempt in range(max_retries + 1):
            try:
                raw = self.generate(system_prompt, user_prompt)
                # Try to extract JSON from the response
                return self._parse_json(raw)
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning(
                    f"JSON parse failed (attempt {attempt + 1}/{max_retries + 1}): {e}"
                )
            except Exception as e:
                # Catch RateLimitError, ClientError, ServerError (503), etc.
                err_str = str(e).lower()
                if any(x in err_str for x in ["429", "503", "rate limit", "quota", "resource_exhausted", "unavailable", "high demand"]):
                    delay = base_delay * (2 ** attempt)
                    logger.warning(f"API busy (Rate limit/503). Sleeping for {delay}s before retry... (attempt {attempt + 1}/{max_retries + 1})")
                    time.sleep(delay)
                    continue
                else:
                    logger.error(f"Unexpected LLM error: {e}")
                    raise e
                    
        logger.error(f"Failed to generate valid JSON after {max_retries + 1} attempts.")
        # Return a safe fallback if all attempts fail
        return {
            "status": "escalated",
            "product_area": "unknown",
            "request_type": "product_issue",
            "response": "This ticket has been escalated to a human agent for further review.",
            "justification": "Agent could not produce a structured response; escalating for safety.",
        }

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Extract and parse JSON from LLM output, handling markdown fences."""
        text = text.strip()
        # Remove markdown code fences if present
        fence_pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
        match = re.search(fence_pattern, text, re.DOTALL)
        if match:
            text = match.group(1).strip()
        return json.loads(text)
