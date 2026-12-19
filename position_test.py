"""Move Map summaries 5 and 6 together. Reuse the original middle condition."""
import json
from pipeline import ROOT, metadata, generate, REDUCE, FINAL_LIMIT
from main import PRIMARY_SIZE
from compare import compare


def run():
    folder = ROOT / "results/revised"
    out = folder / "position"
    out.mkdir(exist_ok=True)
    original = json.loads((folder/f"full/map_reduce_{PRIMARY_SIZE}.json").read_text())
    maps = [c["summary"] for c in original["calls"][:-1]]
    control = original["calls"][-1]
    info = metadata()
    for key in ("digest", "options", "version"):
        assert info[key] == original["config"][key]
    assert len(maps) == 10 and control["prompt"] == REDUCE
    assert control["num_predict"] == FINAL_LIMIT
    assert control["source"] == "\n\n".join(maps)
    runs = {}
    for name, at in [("middle", 4), ("first", 0), ("last", 8)]:
        order = [1, 2, 3, 4, 7, 8, 9, 10]
        order[at:at] = [5, 6]
        log = []
        if name == "middle":
            log.append(control)
        else:
            generate(name, REDUCE, "\n\n".join(maps[i-1] for i in order), FINAL_LIMIT, log)
        record = dict(config=info, order=order, calls=log,
                      metrics=dict(pieces=10, seconds=log[0]["seconds"]))
        runs[name] = record
        (out/f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    compare(runs, (ROOT/"data/summary.txt").read_text(encoding="utf8"), out)


if __name__ == "__main__":
    run()
