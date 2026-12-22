"""Domain-preserving lexical tokenizer for BM25 keyword retrieval."""

from collections.abc import Iterable
import re
import unicodedata

# Preserve technical compounds (TF-IDF, F1-score, GPT-4, LLaMA-3.1, all-MiniLM-L6-v2),
# C-family suffixes (C++, C++20, C#), and decimals/version numbers (3.14, 94.2, v1.2.3)
# while cleanly splitting prose punctuation, slashes, and em/en dashes.
_TECHNICAL_TOKEN_RE = re.compile(
    r"[^\W_]+(?:\+\+[^\W_]*|\#|(?:[-_][^\W_]+|\.[0-9]+)+)?",
    re.UNICODE,
)
_SIMPLE_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_POSSESSIVE_S_RE = re.compile(r"(?<=[^\W_])['’]s\b", re.IGNORECASE | re.UNICODE)
_UNICODE_HYPHEN_TRANSLATION = str.maketrans({"\u2010": "-", "\u2011": "-"})


class BM25Tokenizer:
    """Stateless tokenizer for research text tuned to preserve scientific & ML identifiers.

    Deliberately avoids aggressive stemming and stop-word removal so exact technical
    vocabulary, short acronyms, and versioned identifiers remain faithfully searchable.
    Does not mutate source chunk objects or strings.
    """

    def __init__(
        self,
        *,
        lowercase: bool = True,
        preserve_technical_compounds: bool = True,
    ) -> None:
        self.lowercase = lowercase
        self.preserve_technical_compounds = preserve_technical_compounds
        self._pattern = (
            _TECHNICAL_TOKEN_RE if preserve_technical_compounds else _SIMPLE_TOKEN_RE
        )

    def tokenize(self, text: str) -> list[str]:
        """Tokenize a single input string into normalized BM25 lexical tokens.

        Args:
            text: Raw query or document text. Empty or whitespace-only strings return [].

        Returns:
            Ordered list of lexical tokens.

        Raises:
            ValueError: If `text` is None or not an instance of `str`.
        """
        if not isinstance(text, str):
            raise ValueError(
                f"BM25Tokenizer expects a string, got {type(text).__name__}."
            )

        if not text or not text.strip():
            return []

        normalized = unicodedata.normalize("NFKC", text)
        normalized = normalized.translate(_UNICODE_HYPHEN_TRANSLATION)
        normalized = _POSSESSIVE_S_RE.sub("", normalized)
        if self.lowercase:
            normalized = normalized.lower()

        return self._pattern.findall(normalized)

    def tokenize_batch(self, texts: Iterable[str]) -> list[list[str]]:
        """Tokenize an iterable of document or query strings independently."""
        if texts is None or isinstance(texts, (str, bytes)):
            raise ValueError(
                "BM25Tokenizer.tokenize_batch expects an iterable of strings, not a single string or None."
            )
        return [self.tokenize(item) for item in texts]


_DEFAULT_TOKENIZER = BM25Tokenizer()


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text using the default scientific BM25Tokenizer configuration."""
    return _DEFAULT_TOKENIZER.tokenize(text)
