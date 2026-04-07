# ollama_utils.py — Local Model Utilities

import ollama


def list_local_models():
    """Return a list of locally installed Ollama models with metadata."""
    try:
        response = ollama.list()

        # Newer ollama library returns an object with .models attribute
        # Older versions return a dict with "models" key
        models = response.models if hasattr(response, "models") else response.get("models", [])

        result = []
        for m in models:
            # Handle both object-style and dict-style model entries
            if hasattr(m, "model"):
                name   = m.model or "unknown"
                size   = getattr(m, "size", 0) or 0
                detail = getattr(m, "details", None)
                family = getattr(detail, "family", "unknown") if detail else "unknown"
                params = getattr(detail, "parameter_size", "unknown") if detail else "unknown"
                quant  = getattr(detail, "quantization_level", "unknown") if detail else "unknown"
            else:
                name   = m.get("name") or m.get("model", "unknown")
                size   = m.get("size", 0)
                detail = m.get("details", {})
                family = detail.get("family", "unknown")
                params = detail.get("parameter_size", "unknown")
                quant  = detail.get("quantization_level", "unknown")

            result.append({
                "name":   name,
                "size":   f"{size / 1e9:.1f} GB",
                "family": family,
                "params": params,
                "quant":  quant,
            })
        return result
    except Exception as e:
        print(f"[Ollama Error] Could not list models: {e}")
        return []


def get_first_available_model():
    """Auto-detect and return the name of the first available local model."""
    models = list_local_models()
    if not models:
        raise RuntimeError("No local Ollama models found. Please pull a model first.")
    model_name = models[0]["name"]
    print(f"[Ollama] Using model: {model_name}\n")
    return model_name


def display_local_models(models):
    """Pretty-print local Ollama models to the terminal."""
    print("\n" + "=" * 50)
    print("  LOCAL OLLAMA MODELS ON YOUR SYSTEM")
    print("=" * 50)
    if not models:
        print("  No local models found.")
    for m in models:
        print(f"  Model  : {m['name']}")
        print(f"  Family : {m['family']}  |  Params: {m['params']}  |  Quant: {m['quant']}  |  Size: {m['size']}")
        print("-" * 50)
    print()