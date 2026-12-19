"""One-time download of static BookSum samples and the Gemma tokenizer."""
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / ".venv"
URL = "https://datasets-server.huggingface.co/rows?dataset=kmfoda%2Fbooksum&config=default&split=test"
TOKENIZER = "https://huggingface.co/unsloth/gemma-3-4b-it/resolve/main/tokenizer.json"


def fetch(url, name):
    path = CACHE / name
    if not path.exists():
        with urlopen(url, timeout=120) as response:
            content = response.read()
        path.write_bytes(content)
    return path.read_bytes()


def sample(index, offset, length, filename, title):
    raw = fetch(f"{URL}&offset={offset}&length={length}", filename)
    row = next(x["row"] for x in json.loads(raw)["rows"] if x["row_idx"] == index)
    if row["book_id"] != title:
        raise ValueError("BookSum ordering changed. Check the source.")
    # Join printed line wraps and preserve paragraph boundaries.
    chapter = re.sub(r"(?<!\n)\n(?!\n)", " ", row["chapter"].replace("\r\n", "\n").strip())
    return chapter, row["summary_text"].strip(), dict(index=index, title=title,
        source=row["source"], url=row["summary_url"])


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    blob = fetch(TOKENIZER, "tokenizer.json")
    if hashlib.sha256(blob).hexdigest() != "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795":
        raise ValueError("Tokenizer checksum mismatch")
    full, ref, a = sample(10, 0, 25, "books.json", "The Prince.chapters 20-26")
    demo, short_ref, b = sample(35, 25, 12, "books2.json", "The Prince.chapter 25")
    assert demo in full and ref and short_ref
    for name, value in {"chapter.txt": full, "summary.txt": ref, "demo.txt": demo,
                        "demo_reference.txt": short_ref,
                        "sources.json": json.dumps(dict(dataset="kmfoda/booksum", split="test",
                                                       full=a, demo=b), indent=2)}.items():
        (DATA/name).write_text(value, encoding="utf8", newline="")
    print("BookSum data ready.")
