"""Match output lengths without inspecting the reference or optimizing ROUGE."""
import csv
import re
from metrics import rouge


def clean(draft):
    draft = re.sub(r"(?i)^(?:here[’']s|here is|certainly|okay)[^\n]*:\s*", "", draft.strip())
    return re.sub(r"(?m)^[ \t]*(?:\d+[.)]|[-*])\s+", "", draft).replace("**", "").strip()


def candidates(draft):
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z“\"‘])", clean(draft))
    # For each count favor coverage of the opening, center and closing sentences.
    best = {0: (0, [])}
    for i, sentence in enumerate(sentences):
        weight = (len(sentences)**2 if i in (0, len(sentences)-1) else 0)
        weight += len(sentences) - abs(i - len(sentences)//2)
        for n, (score, chosen) in list(best.items()):
            total = n + len(sentence.split())
            if score + weight > best.get(total, (-1, []))[0]:
                best[total] = score + weight, chosen + [sentence]
    return {n: " ".join(parts) for n, (_, parts) in best.items() if n}


def compare(records, reference, out, target=180):
    choices = {name: candidates(r["calls"][-1]["summary"]) for name, r in records.items()}
    common = set.intersection(*(set(c) for c in choices.values()))
    length = min(common, key=lambda n: (abs(n-target), -n))
    rows = []
    for name, record in records.items():
        summary = choices[name][length]
        (out/f"{name}.txt").write_text(summary, encoding="utf8")
        m = record["metrics"]
        rows.append(dict(method=name, pieces=m["pieces"], seconds=m["seconds"],
                         draft_words=len(record["calls"][-1]["summary"].split()),
                         words=length, **rouge(reference, summary)))
        print(name, summary, rows[-1], sep="\n")
    with (out/"comparison.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
