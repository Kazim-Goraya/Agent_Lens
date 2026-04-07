# agent_core.py — LLM Search & Recommendation Logic

import json
from openai import OpenAI
from ddgs import DDGS

from config import OLLAMA_BASE_URL, OLLAMA_API_KEY, MAX_SEARCH_RESULTS, SYSTEM_PROMPT
from ollama_utils import list_local_models, get_first_available_model, display_local_models

# ── Init OpenAI SDK pointing to local Ollama ──────────────────────────────────
client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)

# ── Tool definition ───────────────────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_duckduckgo",
            "description": "Search the web using DuckDuckGo for latest LLM information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"]
            }
        }
    }
]


# ── Tool execution ────────────────────────────────────────────────────────────
def search_duckduckgo(query: str) -> str:
    """Run a DuckDuckGo search and return results as a string."""
    print(f"[Search] Querying: {query}")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=MAX_SEARCH_RESULTS))
        return json.dumps(results, indent=2)
    except Exception as e:
        return f"Search failed: {e}"


# ── Tool calling loop ─────────────────────────────────────────────────────────
def run_agent(user_query: str, model: str) -> str:
    """
    Run the tool-calling loop:
    1. Send user query to Ollama with tool definitions.
    2. If model calls search tool, execute it and feed results back.
    3. Return final text response.
    """
    messages = [
        {"role": "system",  "content": SYSTEM_PROMPT},
        {"role": "user",    "content": user_query}
    ]

    print("[Agent] Thinking...\n")

    while True:
        response = client.chat.completions.create(
            model=model,
            tools=TOOLS,
            messages=messages
        )

        message = response.choices[0].message

        # No tool call → final answer
        if not message.tool_calls:
            return message.content

        # Process each tool call
        messages.append(message)  # append assistant message with tool_calls

        for tool_call in message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            result = search_duckduckgo(args["query"])

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })


# ── Main entry point ──────────────────────────────────────────────────────────
def main():
    # Show local models
    local_models = list_local_models()
    display_local_models(local_models)

    # Auto-detect first available model
    model = get_first_available_model()

    # Get user query
    print("=" * 50)
    print("  LLM RECOMMENDATION AGENT")
    print("=" * 50)
    user_query = input("Describe your agentic workflow:\n> ").strip()

    if not user_query:
        print("No input provided. Exiting.")
        return

    # Run agent
    final_response = run_agent(user_query, model)

    # Print result
    print("\n" + "=" * 50)
    print("  RECOMMENDED LLMs FOR YOUR WORKFLOW")
    print("=" * 50)
    print(final_response)
    print("=" * 50)


if __name__ == "__main__":
    main()