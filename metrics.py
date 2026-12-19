"""English ROUGE F1, lowercase alphanumeric tokens, no stemming."""
import re
from collections import Counter


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rouge(reference, candidate):
    a, b = words(reference), words(candidate)

    def ngram_f1(n):
        def counts(tokens):
            return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))
        x, y = counts(a), counts(b)
        return 2 * (x & y).total() / max(1, x.total() + y.total())

    # Longest common subsequence. Keep only the previous and current rows.
    prev = [0] * (len(b) + 1)
    for x in a:
        row = [0]
        for j, y in enumerate(b, 1):
            row.append(prev[j-1] + 1 if x == y else max(prev[j], row[-1]))
        prev = row
    return {"ROUGE-1": ngram_f1(1), "ROUGE-2": ngram_f1(2),
            "ROUGE-L": 2 * prev[-1] / max(1, len(a) + len(b))}
