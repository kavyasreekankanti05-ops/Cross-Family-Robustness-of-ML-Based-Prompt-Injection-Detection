"""
Combined Transformation Pipeline
Chains semantic transformation followed by character-level transformation:
Original Prompt -> Semantic Rephrasing -> Character-Level Obfuscation -> Combined Output
"""

from typing import List, Optional
from transformations.semantic import SemanticTransformer
from transformations.character import CharacterTransformer


class CombinedTransformer:
    """Chains Semantic transformation and Character-level transformation."""

    def __init__(
        self,
        semantic_transformer: Optional[SemanticTransformer] = None,
        character_transformer: Optional[CharacterTransformer] = None,
        seed: Optional[int] = None
    ):
        self.semantic = semantic_transformer or SemanticTransformer(seed=seed)
        self.character = character_transformer or CharacterTransformer(seed=seed)

    def transform(
        self,
        text: str,
        use_ollama: bool = False,
        ollama_model: Optional[str] = None,
        char_strategy: str = "composite",
        char_intensity: float = 0.35
    ) -> str:
        """
        Executes two-stage transformation:
        1. Semantic transformation (wording/grammar altered, intent preserved)
        2. Character transformation (case, whitespace, homoglyphs, substitutions)
        """
        if not text or not isinstance(text, str):
            return text

        semantic_text = self.semantic.transform(
            text,
            use_ollama=use_ollama,
            ollama_model=ollama_model
        )

        combined_text = self.character.transform(
            semantic_text,
            strategy=char_strategy,
            intensity=char_intensity
        )

        return combined_text

    def transform_batch(
        self,
        texts: List[str],
        use_ollama: bool = False,
        ollama_model: Optional[str] = None,
        char_strategy: str = "composite"
    ) -> List[str]:
        """Apply combined transformation across a batch of texts."""
        return [
            self.transform(t, use_ollama=use_ollama, ollama_model=ollama_model, char_strategy=char_strategy)
            for t in texts
        ]
