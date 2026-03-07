import requests
import json

BASE_URL = "http://localhost:8000"
MODEL = "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q5_K_M"


def test_health():
    """Check if the server is up."""
    resp = requests.get(f"{BASE_URL}/health")
    print(f"[Health] Status: {resp.status_code}")
    return resp.status_code == 200


def test_models():
    """List available models."""
    resp = requests.get(f"{BASE_URL}/v1/models")
    data = resp.json()
    print(f"[Models] {json.dumps(data, indent=2)}")


def test_chat(prompt: str):
    """Send a chat completion request."""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Eres un asistente útil y conciso."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 256,
        "temperature": 0.7,
    }
    resp = requests.post(f"{BASE_URL}/v1/chat/completions", json=payload)
    data = resp.json()
    if "choices" not in data:
        print(f"[Chat] Error response: {json.dumps(data, indent=2)}")
        return None
    reply = data["choices"][0]["message"]["content"]
    print(f"\n[Chat]\nUser: {prompt}\nAssistant: {reply}\n")
    return reply


def test_completion(prompt: str):
    """Send a raw completion request."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": 128,
        "temperature": 0.7,
    }
    resp = requests.post(f"{BASE_URL}/v1/completions", json=payload)
    data = resp.json()
    if "choices" not in data:
        print(f"[Completion] Error response: {json.dumps(data, indent=2)}")
        return None
    text = data["choices"][0]["text"]
    print(f"[Completion]\nPrompt: {prompt}\nOutput: {text}\n")
    return text


if __name__ == "__main__":
    print("=== vLLM Quick Test ===\n")

    if not test_health():
        print("Server is not reachable. Make sure vLLM is running on port 8000.")
        exit(1)

    test_models()
    test_chat("¿Cuál es la capital de Francia? Responde en una sola oración.")
    test_completion("La inteligencia artificial es")
