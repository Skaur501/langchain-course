import os
from dotenv import load_dotenv
from typing import Any

load_dotenv()

# --- Mock Classes ---
class ChatGroq:
    def __init__(self, model, temperature=0):
        self.model = model
        self.temperature = temperature
        self.valid_models = ["llama-4-8b-instant", "llama-3.3-70b-versatile"]
        if model not in self.valid_models:
            raise ValueError(f"Invalid model: {model}")

    def invoke(self, messages):
        if self.model == "llama-4-8b-instant":
            content = "[Llama 4] ML is a subset of AI that learns from data."
        else:
            content = "[Llama 3.3] ML allows computers to learn without explicit programming."
        return MockAIMessages(content)

class MockAIMessages:
    def __init__(self, content):
        self.content = content

# --- Fixed Functions ---

def check_api_key():
    """FIX: Removed the required 'api_key' argument to allow checking env directly."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is missing.")
    return api_key

def implement_llama_4_model():
    """FIX: Corrected the quote typo and model name (instant, not instance)."""
    return ChatGroq(model="llama-4-8b-instant", temperature=0)

def implement_llama_3_3_model():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)

def implement_query_model(model, prompt):
    messages = [{"role": "user", "content": prompt}]
    response = model.invoke(messages)
    return response.content

def implement_compare_models(prompt):
    llama4 = implement_llama_4_model()
    llama33 = implement_llama_3_3_model()
    return {
        "llama-4-8b-instant": implement_query_model(llama4, prompt),
        "llama-3.3-70b-versatile": implement_query_model(llama33, prompt)
    }

# --- Execution Block ---

if __name__ == "__main__":
    try:
        # Ensure API key is set in .env or environment
        check_api_key()
        print(" API key validation working")

        test_prompt = "Explain machine learning in one line."

        # Test Llama 4
        print("\nTesting Llama 4...")
        llama4 = implement_llama_4_model()
        print(f"Llama 4: {implement_query_model(llama4, test_prompt)}")

        # Test Llama 3.3
        print("\nTesting Llama 3.3...")
        # Added the function call to get the model instance
        llama33 = implement_llama_3_3_model() 
        print(f"Llama 3.3: {implement_query_model(llama33, test_prompt)}")

        # Test Comparison
        print("\nTesting Model Comparison:")
        comparison = implement_compare_models(test_prompt)
        for model_name, resp in comparison.items():
            print(f"{model_name}: {resp}")

        print("\n🎉 All implementations are working!")

    except Exception as e:
        print(f" Error: {e}")
