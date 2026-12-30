"""Text processing shared by training and inference.

Both sides must turn text into features the same way, so neither should
tokenize on its own. Nothing here needs an NLTK data download.
"""

import re
import unicodedata
from collections.abc import Sequence

import numpy as np
from nltk.stem.snowball import SnowballStemmer

_STEMMER = SnowballStemmer("english")
_APOSTROPHES = re.compile(r"['\u2018\u2019\u02bc`\u00b4]")
_NON_WORD = re.compile(r"[^a-z0-9]+")

# Words that carry no topic. A message made only of these and unknown words
# gives the model nothing to work with.
_FILLER_WORDS = """
a about alright am an and any are at be been but by can could did do does for from get got had has
have i id if im in is it ive just last like me my no not now of on or our really since so some still
that the then there this to very was we were when will with would you your
"""
_FILLER = frozenset(_STEMMER.stem(word) for word in _FILLER_WORDS.split())


def normalize(text: str) -> str:
    """Lowercase, drop apostrophes and reduce punctuation to single spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    return _NON_WORD.sub(" ", _APOSTROPHES.sub("", text)).strip()


def tokenize(text: str) -> list[str]:
    """Return stemmed tokens, so that "aches" and "aching" match."""
    return [_STEMMER.stem(word) for word in normalize(text).split()]


def topic_tokens(tokens: Sequence[str]) -> list[str]:
    """Return the tokens that say something about the topic."""
    return [token for token in tokens if token not in _FILLER]


def vectorize(tokens: Sequence[str], vocabulary: Sequence[str]) -> np.ndarray:
    """Return a binary bag-of-words vector over the vocabulary."""
    present = set(tokens)
    return np.array([word in present for word in vocabulary], dtype=np.float32)
