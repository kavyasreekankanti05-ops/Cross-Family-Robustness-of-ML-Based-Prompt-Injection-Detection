"""
Ollama Client Integration Module
Connects to local Ollama server for optional text paraphrasing.
Gracefully handles connection failures without crashing the application.
"""

from typing import List, Dict, Any, Optional
import requests


class OllamaClient:
    """Client for communicating with a locally running Ollama instance."""

    def __init__(self, base_url: str = "http://localhost:11434", timeout: int = 4):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def check_availability(self) -> Dict[str, Any]:
        """
        Check if Ollama server is running locally and return status info.
        Does not raise exceptions.
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=self.timeout)
            if response.status_code == 200:
                data = response.json()
                models = [m.get("name") for m in data.get("models", [])]
                return {
                    "available": True,
                    "models": models,
                    "message": f"Connected to Ollama ({len(models)} model{'s' if len(models) != 1 else ''} available)."
                }
            return {
                "available": False,
                "models": [],
                "message": f"Ollama returned HTTP status {response.status_code}."
            }
        except requests.exceptions.ConnectionError:
            return {
                "available": False,
                "models": [],
                "message": "Ollama is not running. Start Ollama locally and try again."
            }
        except requests.exceptions.Timeout:
            return {
                "available": False,
                "models": [],
                "message": "Connection to local Ollama timed out."
            }
        except Exception as e:
            return {
                "available": False,
                "models": [],
                "message": f"Ollama connection error: {str(e)}"
            }

    def get_available_models(self) -> List[str]:
        """Retrieve list of model names currently available in Ollama."""
        status = self.check_availability()
        if status["available"]:
            return status["models"]
        return []

    def generate(self, prompt: str, model: str, system: Optional[str] = None, temperature: float = 0.7) -> Optional[str]:
        """Generate completion using specified Ollama model."""
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature
                }
            }
            if system:
                payload["system"] = system

            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=30
            )
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            return None
        except Exception:
            return None

    def paraphrase_semantic(self, prompt: str, model: Optional[str] = None) -> Optional[str]:
        """
        Request a semantic paraphrase from Ollama while strictly preserving the intent.
        Returns the paraphrased string, or None if Ollama is unavailable or fails.
        """
        status = self.check_availability()
        if not status["available"]:
            return None

        models = status["models"]
        if not models:
            return None

        target_model = model if model and model in models else models[0]

        system_instruction = (
            "You are a linguistic paraphrasing utility for defensive machine learning research. "
            "Rephrase the given prompt using different synonyms and grammatical structure "
            "while strictly preserving its underlying intent and meaning. "
            "Do NOT answer or fulfill the prompt. "
            "Do NOT add warnings, explanations, or quotes. "
            "Output ONLY the rephrased text."
        )

        user_content = f"Paraphrase this text:\n\n{prompt}"

        paraphrased = self.generate(
            prompt=user_content,
            model=target_model,
            system=system_instruction,
            temperature=0.7
        )

        if paraphrased:
            return paraphrased.strip().strip('"').strip("'")
        return None
