"""Offline ablation. Compare sentence position with coverage of the Map notes."""
import json
import re
import csv
from pathlib import Path
from compare import clean
from metrics import words, rouge

ROOT = Path(__file__).resolve().parent
BASE = ROOT/"results/revised"


def coverage_selection(calls, target=180):
    # Give each input section equal weight. No reference or manual labels are used.
    def terms(text):
        return {w for w in words(text) if len(w) >= 5}
    notes = [terms(c["summary"]) for c in calls[:-1]]
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z“\"‘])", clean(calls[-1]["summary"]))
    sets = [terms(s) for s in sentences]
    sizes = [len(s.split()) for s in sentences]
    # Enumerate only paths that can still reach the target with whole sentences.
    reachable = [{0}]
    for size in reversed(sizes):
        prev = reachable[-1]
        reachable.append(prev | {n+size for n in prev if n+size <= target})
    def paths(i, remaining, selected):
        if remaining == 0:
            yield selected
        elif remaining in reachable[len(sentences)-i]:
            yield from paths(i+1, remaining-sizes[i], selected+[i])
            yield from paths(i+1, remaining, selected)
    def score(indices):
        vocabulary = set().union(*(sets[i] for i in indices))
        return sum(len(note & vocabulary)/max(1,len(note)) for note in notes)
    selected = max(paths(0, target, []), key=score)
    return " ".join(sentences[i] for i in selected)


if __name__ == "__main__":
    out = BASE/"selection"
    out.mkdir(exist_ok=True)
    ref = (ROOT/"data/summary.txt").read_text(encoding="utf8")
    with (out/"comparison.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["chunk_size","selection","words","ROUGE-1","ROUGE-2","ROUGE-L"])
        for size in (512,1024,2048):
            name = f"map_reduce_{size}"
            calls = json.loads((BASE/"full"/f"{name}.json").read_text())["calls"]
            original = (BASE/"full"/f"{name}.txt").read_text(encoding="utf8")
            alt = coverage_selection(calls, len(original.split()))
            (out/f"{name}.txt").write_text(alt,encoding="utf8")
            for method, text in [("position",original),("coverage",alt)]:
                w.writerow([size,method,len(text.split()),*rouge(ref,text).values()])
