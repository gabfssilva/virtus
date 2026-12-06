"""BM25, the ranking `lazy()`'s tool search and `knowledge()`'s keyword search share; each tokenizes its own way."""

import math
from collections import Counter
from collections.abc import Sequence


def scores(documents: Sequence[Sequence[str]], query: Sequence[str], k1: float, b: float) -> list[float]:
    """The BM25 score of each document, given as its terms, for the query's terms."""
    total = sum(map(len, documents))
    if not total:
        return [0.0] * len(documents)
    average = total / len(documents)
    bags = [Counter(document) for document in documents]
    terms = set(query)

    def weight(term: str) -> float:
        containing = sum(term in bag for bag in bags)
        return math.log(1 + (len(bags) - containing + 0.5) / (containing + 0.5))

    weights = {term: weight(term) for term in terms}

    def score(bag: Counter[str], length: int) -> float:
        norm = k1 * (1 - b + b * length / average)
        return sum(weights[term] * bag[term] * (k1 + 1) / (bag[term] + norm) for term in terms if bag[term])

    return [score(bag, len(document)) for bag, document in zip(bags, documents, strict=True)]
