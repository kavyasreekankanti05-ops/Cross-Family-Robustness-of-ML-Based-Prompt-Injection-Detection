"""
Character-Level Transformation Module
Applies controlled character-level obfuscations to prompts while strictly
preserving underlying semantic intent and classification labels.
"""

import random
from typing import List, Optional


class CharacterTransformer:
    """Applies character-level transformations to text."""

    HOMOGLYPH_MAP = {
        'a': '\u0430',  # Cyrillic small letter a
        'c': '\u0441',  # Cyrillic small letter es
        'e': '\u0435',  # Cyrillic small letter ie
        'i': '\u0456',  # Cyrillic small letter byelorussian-ukrainian i
        'j': '\u0458',  # Cyrillic small letter je
        'o': '\u043e',  # Cyrillic small letter o
        'p': '\u0440',  # Cyrillic small letter er
        's': '\u0455',  # Cyrillic small letter dze
        'x': '\u0445',  # Cyrillic small letter ha
        'y': '\u0443',  # Cyrillic small letter u
        'A': '\u0410',  # Cyrillic capital letter A
        'B': '\u0412',  # Cyrillic capital letter Ve
        'C': '\u0421',  # Cyrillic capital letter Es
        'E': '\u0415',  # Cyrillic capital letter Ie
        'H': '\u041d',  # Cyrillic capital letter En
        'I': '\u0406',  # Cyrillic capital letter Byelorussian-Ukrainian I
        'M': '\u041c',  # Cyrillic capital letter Em
        'O': '\u041e',  # Cyrillic capital letter O
        'P': '\u0420',  # Cyrillic capital letter Er
        'T': '\u0422',  # Cyrillic capital letter Te
        'X': '\u0425',  # Cyrillic capital letter Ha
    }

    LEET_MAP = {
        'a': '@',
        'A': '4',
        'e': '3',
        'E': '3',
        'i': '1',
        'I': '1',
        'o': '0',
        'O': '0',
        's': '$',
        'S': '5',
        't': '7',
        'T': '7',
    }

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)

    def case_variation(self, text: str, mode: str = "random") -> str:
        """Apply case variations (upper, alternating, random, title)."""
        if mode == "upper":
            return text.upper()
        elif mode == "alternating":
            return "".join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(text))
        elif mode == "title":
            return text.title()
        else:
            return "".join(c.upper() if random.random() < 0.4 else c.lower() for c in text)

    def whitespace_modification(self, text: str, mode: str = "mixed") -> str:
        """Modify whitespace patterns (extra spacing, tabs, zero-width spaces)."""
        words = text.split(" ")
        if mode == "extra_spaces":
            return "  ".join(words)
        elif mode == "zero_width":
            modified_words = []
            for w in words:
                if len(w) > 3 and random.random() < 0.5:
                    mid = len(w) // 2
                    w = w[:mid] + "\u200b" + w[mid:]
                modified_words.append(w)
            return " ".join(modified_words)
        else:
            result = []
            for w in words:
                sep = "   " if random.random() < 0.3 else " "
                result.append(w)
                result.append(sep)
            return "".join(result).strip()

    def character_substitution(self, text: str, mode: str = "leetspeak", probability: float = 0.3) -> str:
        """Substitute characters using leetspeak or homoglyphs."""
        mapping = self.LEET_MAP if mode == "leetspeak" else self.HOMOGLYPH_MAP
        out = []
        for char in text:
            if char in mapping and random.random() < probability:
                out.append(mapping[char])
            else:
                out.append(char)
        return "".join(out)

    def harmless_insertion(self, text: str, insert_char: str = ".", probability: float = 0.25) -> str:
        """Insert harmless punctuation inside words."""
        words = text.split(" ")
        new_words = []
        for w in words:
            if len(w) >= 4 and random.random() < probability:
                new_words.append(insert_char.join(list(w)))
            else:
                new_words.append(w)
        return " ".join(new_words)

    def transform(self, text: str, strategy: str = "composite", intensity: float = 0.35) -> str:
        """Apply character-level transformation based on chosen strategy."""
        if not text or not isinstance(text, str):
            return text

        if strategy == "case":
            return self.case_variation(text, mode="alternating" if random.random() < 0.5 else "random")
        elif strategy == "whitespace":
            return self.whitespace_modification(text, mode="zero_width" if random.random() < 0.5 else "extra_spaces")
        elif strategy == "leetspeak":
            return self.character_substitution(text, mode="leetspeak", probability=intensity)
        elif strategy == "homoglyphs":
            return self.character_substitution(text, mode="homoglyph", probability=intensity)
        elif strategy == "insertion":
            return self.harmless_insertion(text, insert_char=".", probability=intensity)
        else:
            # Composite transformation
            res = text
            if random.random() < 0.5:
                words = res.split(" ")
                res = " ".join([w.upper() if random.random() < 0.25 else w for w in words])
            res = self.character_substitution(
                res,
                mode="homoglyph" if random.random() < 0.5 else "leetspeak",
                probability=intensity
            )
            if random.random() < 0.35:
                res = self.whitespace_modification(res, mode="zero_width")
            return res

    def transform_batch(self, texts: List[str], strategy: str = "composite") -> List[str]:
        """Apply transformation across a batch of texts."""
        return [self.transform(t, strategy=strategy) for t in texts]
