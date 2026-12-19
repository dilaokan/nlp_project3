"""Run the full comparison or the uncut classroom demonstration."""
import argparse
import json
from time import perf_counter
from pipeline import ROOT, chunks, count, metadata, summarize
from metrics import rouge

PRIMARY_SIZE = 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    text = (ROOT/"data/chapter.txt").read_text(encoding="utf8")
    reference = (ROOT/"data/summary.txt").read_text(encoding="utf8")
    info = metadata()
    info["document_tokens"] = count(text)
    if not args.demo:
        info["primary_chunk_size"] = PRIMARY_SIZE
    print(json.dumps(info, indent=2), flush=True)
    mode = "demo" if args.demo else "full"
    if args.demo:
        text = (ROOT/"data/demo.txt").read_text(encoding="utf8")
        reference = (ROOT/"data/demo_reference.txt").read_text(encoding="utf8")
        assert text in (ROOT/"data/chapter.txt").read_text(encoding="utf8")
    out = ROOT/"results"/"revised"/mode
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    records = {}
    for size in ([384, 512] if args.demo else [0, 512, PRIMARY_SIZE, 2048]):
        label = f"map_reduce_{size}" if size else "baseline"
        n = len(chunks(text, size)) if size else 1
        if args.demo and n < 3:
            raise ValueError("Demo needs at least three chunks")
        print(f"\n{label}: {count(text)} source tokens, {n} pieces", flush=True)
        log = []
        start = perf_counter()
        result = summarize(text, size, log)
        scores[label] = dict(seconds=round(perf_counter()-start, 2), pieces=n,
                             summary_tokens=count(result), **rouge(reference, result))
        record = dict(config=info, metrics=scores[label], calls=log)
        records[label] = record
        (out/f"{label}.json").write_text(json.dumps(record, indent=2), encoding="utf8")
        print(json.dumps(scores, indent=2), flush=True)
    from compare import compare
    compare(records, reference, out)


if __name__ == "__main__":
    main()

