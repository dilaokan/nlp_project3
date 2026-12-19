"""VS Code presentation entry points. Use the VIDEO configurations in Run and Debug."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main
from metrics import rouge

SAVED = ROOT / "results/revised"


def read(path):
    return path.read_text(encoding="utf8")


def show_scores(folder, names, reference):
    print("\nLength-matched summaries  |  ROUGE F1 recalculated now")
    print(f"{'Method':<20} {'Words':>6} {'R-1':>8} {'R-2':>8} {'R-L':>8}")
    for name in names:
        summary = read(folder / f"{name}.txt")
        scores = rouge(read(ROOT / "data" / reference), summary)
        print(f"{name:<20} {len(summary.split()):6} " +
              " ".join(f"{v:8.4f}" for v in scores.values()))


def orders(folder):
    names = ["first", "middle", "last"]
    print("\nF1  |  Moving notes 5 and 6 together")
    for name in names:
        run = json.loads(read(folder / f"{name}.json"))
        print(f"{name:7}  {run['order']}   {run['calls'][0]['input_tokens']} prompt tokens")
    show_scores(folder, names, "summary.txt")


def live():
    # Only the presentation process uses these temporary paths.
    with TemporaryDirectory(prefix="booksum-video-") as tmp:
        work = Path(tmp)
        data = work / "data"
        data.mkdir()
        for name in ["summary.txt", "chapter.txt", "demo.txt", "demo_reference.txt"]:
            shutil.copyfile(ROOT / "data" / name, data / name)
        target = work / "results/revised"
        print("LIVE  |  Chapter 25, same input and reference for both limits")
        main.ROOT = work
        sys.argv = ["main.py", "--demo"]
        main.main()
        show_scores(target / "demo", ["map_reduce_384", "map_reduce_512"], "demo_reference.txt")

if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]:
        live()
    elif sys.argv[1:] == ["orders"]:
        print("F1  |  Previously generated summaries. No new inference.")
        orders(SAVED / "position")
    else:
        print("Select a presentation in VS Code Run and Debug.")
