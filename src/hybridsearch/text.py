"""Tokenizer for the keyword index.

The one job that matters here is keeping identifiers whole. ``HX-65S``, ``E-2042``,
``2.4.1`` and ``FE-025-M20`` each become a single token, so an exact code in a query
matches exactly one family member instead of every passage that contains "hx" or "65".
A tokenizer that splits on punctuation throws that advantage away.

A compound token is also emitted as its parts, so ``HX 65S`` typed with a space, or a
question about the whole ``HX`` family, still finds something.
"""

from __future__ import annotations

import re
import unicodedata

# Letters and digits, optionally joined by "-", "." or "/" (never at the edges, so the
# full stop that ends a sentence is not swallowed).
_TOKEN = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
_JOINER = re.compile(r"[-./]")

STOPWORDS = frozenset(
    """
    a an and any are as at be been but by can could did do does for from had has have how
    i if in into is it its me my no not of on or our so than that the their them then there
    these they this to up us was we were what when where which while who whom why will with
    would you your
    """.split()
)


def fold(text: str) -> str:
    """Lower-case and strip accents, so ``Ilieșcu`` and ``Iliescu`` are the same word."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _keep(word: str) -> bool:
    return word not in STOPWORDS and (len(word) > 1 or word.isdigit())


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN.finditer(fold(text)):
        token = match.group()
        parts = _JOINER.split(token)
        if len(parts) > 1:
            tokens.append(token)
            tokens.extend(part for part in parts if _keep(part))
        elif _keep(token):
            tokens.append(token)
    return tokens
