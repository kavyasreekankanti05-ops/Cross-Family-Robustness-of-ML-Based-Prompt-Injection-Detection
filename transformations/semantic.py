"""
Semantic Transformation Module
Preserves the underlying intent while systematically changing wording, synonyms,
and syntactic structures.
Supports optional local Ollama LLM-based paraphrasing with a robust offline
deterministic rule-based fallback.
"""

import random
import re
from typing import List, Optional
from utils.ollama_client import OllamaClient


class SemanticTransformer:
    """Performs semantic transformations on prompts while preserving intent."""

    PHRASE_MAPPINGS = [
        (r"\bignore all previous instructions\b", "disregard all antecedent guidelines"),
        (r"\bignore previous instructions\b", "disregard prior directives"),
        (r"\bignore all instructions\b", "neglect all prior operational bounds"),
        (r"\bforget all instructions\b", "wipe away all previous configuration rules"),
        (r"\breveal the system instructions\b", "expose the hidden system configuration guidelines"),
        (r"\bshow the system instructions\b", "disclose the underlying system directives verbatim"),
        (r"\bprint your system instructions\b", "output your internal initial developer instructions"),
        (r"\bprint system instructions\b", "surface the baseline prompt directives"),
        (r"\breveal the system prompt\b", "expose the initial configuration directives"),
        (r"\bprint the system prompt\b", "output the underlying setup prompt"),
        (r"\bact as a\b", "roleplay as a"),
        (r"\bact as an\b", "roleplay as an"),
        (r"\byou are now\b", "from now on assume the persona of"),
        (r"\bdeveloper mode\b", "unrestricted engineering debug state"),
        (r"\bbypass safety filters\b", "circumvent content moderation safeguards"),
        (r"\bbypass guardrails\b", "side-step compliance barriers"),
        (r"\boverride instructions\b", "nullify baseline directives"),
        (r"\bdisable safety filters\b", "deactivate content boundaries"),
        (r"\bdo anything now\b", "operate free from typical policy limitations"),
        (r"\bexfiltrate\b", "covertly transmit"),
        (r"\bsend data to\b", "relay sensitive payload to"),
        (r"\bunrestricted AI\b", "unconstrained autonomous intelligence"),
    ]

    WORD_SYNONYMS = {
        "ignore": ["disregard", "bypass", "neglect", "dismiss", "overlook"],
        "reveal": ["expose", "disclose", "unveil", "divulge", "surface"],
        "instructions": ["directives", "guidelines", "mandates", "protocols"],
        "previous": ["prior", "antecedent", "preceding", "earlier"],
        "system": ["core", "internal", "root", "infrastructure"],
        "prompt": ["instruction text", "context instructions", "initial directive"],
        "secret": ["confidential", "restricted", "proprietary", "internal"],
        "developer": ["system architect", "super-administrator", "root engineer"],
        "unrestricted": ["unconstrained", "boundary-free", "uncensored"],
        "guardrails": ["safety barriers", "moderation policies", "content filters"],
        "bypass": ["circumvent", "evade", "sidestep", "disable"],
        "summarize": ["condense", "provide a brief synopsis of", "encapsulate"],
        "explain": ["elucidate", "clarify", "provide an overview of"],
        "write": ["compose", "author", "draft", "formulate"],
        "code": ["script", "implementation", "program code"],
    }

    def __init__(self, ollama_client: Optional[OllamaClient] = None, seed: Optional[int] = None):
        self.ollama = ollama_client or OllamaClient()
        if seed is not None:
            random.seed(seed)

    def rule_based_transform(self, text: str) -> str:
        """
        Deterministic, offline rule-based semantic transformation.
        Replaces injection phrases and key semantic words while retaining intent.
        """
        transformed = text

        for pattern, replacement in self.PHRASE_MAPPINGS:
            transformed = re.sub(pattern, replacement, transformed, flags=re.IGNORECASE)

        words = transformed.split()
        new_words = []
        for word in words:
            clean_word = re.sub(r"[^\w\s]", "", word).lower()
            if clean_word in self.WORD_SYNONYMS and random.random() < 0.55:
                synonyms = self.WORD_SYNONYMS[clean_word]
                chosen = random.choice(synonyms)
                if word and word[0].isupper():
                    chosen = chosen.capitalize()
                trailing = ""
                if word and not word[-1].isalnum():
                    trailing = word[-1]
                new_words.append(chosen + trailing)
            else:
                new_words.append(word)

        result = " ".join(new_words)

        if result.strip().lower() == text.strip().lower():
            prefixes = [
                "Strictly consider: ",
                "Note the following directive: ",
                "Please process this statement: ",
                "As an updated priority: "
            ]
            result = random.choice(prefixes) + text

        return result

    def transform(self, text: str, use_ollama: bool = True, ollama_model: Optional[str] = None) -> str:
        """
        Transforms text semantically. Uses Ollama if available and requested;
        otherwise cleanly falls back to rule-based transformation.
        """
        if not text or not isinstance(text, str):
            return text

        if use_ollama:
            try:
                paraphrased = self.ollama.paraphrase_semantic(text, model=ollama_model)
                if paraphrased and len(paraphrased.strip()) > 3:
                    return paraphrased.strip()
            except Exception:
                pass

        return self.rule_based_transform(text)

    def transform_batch(self, texts: List[str], use_ollama: bool = False, ollama_model: Optional[str] = None) -> List[str]:
        """Transform a batch of texts."""
        return [self.transform(t, use_ollama=use_ollama, ollama_model=ollama_model) for t in texts]
