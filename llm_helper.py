# llm_helper.py
import os
import json
from openai import OpenAI

# ⚙️ Get API key (from env or session)
def call_openrouter_llm(user_query: str, context_text: str = "", api_key: str = None):
    """
    Handles all LLM calls for Smart Analyst Bot.
    Works dynamically with OpenRouter or OpenAI models.
    """
    api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")

    if not api_key:
        return "⚠️ Missing API key for OpenRouter/OpenAI. Please set your OPENROUTER_API_KEY."

    try:
        client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
        messages = [
            {"role": "system", "content": "You are a data analyst expert. Analyze data-related queries using provided context."},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion:\n{user_query}"}
        ]

        response = client.chat.completions.create(
            model="openrouter/anthropic/claude-3.5-sonnet",
            messages=messages,
            max_tokens=500,
            temperature=0.3,
        )

        # Handle both object and text responses
        try:
            text = response.choices[0].message.content
        except Exception:
            text = str(response)

        return text

    except Exception as e:
        return f"❌ LLM request failed: {e}"
