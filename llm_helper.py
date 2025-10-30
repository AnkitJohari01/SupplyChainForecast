<<<<<<< HEAD
# llm_helper.py — unified LLM wrapper for Smart Analyst Bot (OpenAI, OpenRouter, Groq, etc.)

import os
import json
from typing import Optional, Dict, Any
from openai import OpenAI

# -------------------------------------------------------------------
# Auto-detect which API key & provider to use
# -------------------------------------------------------------------

def get_llm_client():
    """
    Dynamically create an LLM client depending on available environment variables.
    Supports OpenAI, OpenRouter, and Groq.
    """
    if os.getenv("OPENROUTER_API_KEY"):
        base_url = "https://openrouter.ai/api/v1"
        api_key = os.getenv("OPENROUTER_API_KEY")
    elif os.getenv("OPENAI_API_KEY"):
        base_url = "https://api.openai.com/v1"
        api_key = os.getenv("OPENAI_API_KEY")
    elif os.getenv("GROQ_API_KEY"):
        base_url = "https://api.groq.com/openai/v1"
        api_key = os.getenv("GROQ_API_KEY")
    else:
        raise ValueError("No valid API key found. Please set OPENROUTER_API_KEY, OPENAI_API_KEY, or GROQ_API_KEY.")
    
    return OpenAI(base_url=base_url, api_key=api_key)


# -------------------------------------------------------------------
# Core function: Ask the LLM
# -------------------------------------------------------------------

def ask_llm(prompt: str,
            system_prompt: Optional[str] = None,
            model: str = "gpt-4o-mini",
            temperature: float = 0.2,
            max_tokens: int = 800) -> str:
    """
    Sends a prompt to the LLM and returns its text response.
    Automatically works with OpenAI / OpenRouter / Groq.
    """

    client = get_llm_client()

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"❌ LLM Error: {str(e)}"


# -------------------------------------------------------------------
# Legacy wrapper — for compatibility with older files
# -------------------------------------------------------------------

def call_openrouter_llm(prompt):
    import requests, os
    headers = {"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}"}
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "Answer strictly based on context. If data not found, say 'NOT_IN_DATASET'."},
            {"role": "user", "content": prompt}
        ]
    }
    response = requests.post("https://openrouter.ai/api/v1/chat/completions", json=payload, headers=headers)
    return response.json()["choices"][0]["message"]["content"]



# -------------------------------------------------------------------
# Optional: Structured output helper (for JSON-style answers)
# -------------------------------------------------------------------

def ask_llm_json(prompt: str,
                 system_prompt: Optional[str] = None,
                 model: str = "gpt-4o-mini",
                 temperature: float = 0.1) -> Dict[str, Any]:
    """
    Same as ask_llm but expects structured (JSON) output.
    Safely parses and returns a Python dict.
    """
    raw_output = ask_llm(prompt, system_prompt, model, temperature)
    try:
        return json.loads(raw_output)
    except json.JSONDecodeError:
        return {"raw_output": raw_output, "error": "Invalid JSON output"}
=======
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
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e
