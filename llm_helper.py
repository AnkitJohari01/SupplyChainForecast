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
