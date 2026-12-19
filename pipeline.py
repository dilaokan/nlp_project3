"""Local Gemma 3 summarization. Only the loopback Ollama server is used."""
import json
import re
from pathlib import Path
from time import perf_counter
from urllib.request import Request, build_opener, ProxyHandler
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
MODEL = "gemma3:4b-it-qat"
OPTIONS = dict(num_ctx=4096, temperature=0, seed=42, top_k=64, top_p=0.95,
               repeat_penalty=1.0, stop=["<end_of_turn>"])
MAP = ("State the author's main claim and its conditions in 2 short English sentences "
       "(40–55 words total). Distinguish advice from views the author rejects. "
       "Keep names with their own examples. Ignore editorial notes. "
       "Begin directly with the claim. No introductions, headings or word counts.")
FINAL = ("Summarize the supplied material in English. Write 15 self-contained short "
         "sentences totalling about 260 words. Cover the beginning, middle and end "
         "in order. Preserve exceptions and criticisms. Keep historical examples "
         "separate and attribute each accurately. Use only the supplied evidence. "
         "Name the subject in each sentence. Give plain prose without any preface, "
         "title, numbering, markdown or word count.")
REDUCE = FINAL + " Merge repeated ideas across these ordered passage summaries."
FINAL_LIMIT = 640
tokenizer = Tokenizer.from_file(str(ROOT / ".venv/tokenizer.json")).compile()


def count(text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def prefix_end(text, limit):
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if count(text[:mid]) <= limit:
            low = mid
        else:
            high = mid - 1
    return low


def chunks(text, limit):
    """Pack complete paragraphs, then sentences, splitting oversized sentences last."""
    if limit < 1:
        raise ValueError("Positive limit required")
    parts, current = [], ""

    def add(unit):
        nonlocal current
        if current and count(current + unit) > limit:
            parts.append(current)
            current = ""
        current += unit

    for paragraph in text.splitlines(keepends=True):
        if count(paragraph) <= limit:
            add(paragraph)
            continue
        for sentence in re.split(r"(?<=[.!?])(?=\s)", paragraph):
            while count(sentence) > limit:
                # Split on a character boundary so no Unicode text is discarded.
                end = prefix_end(sentence, limit)
                if not end:
                    raise ValueError("Limit too small for one character")
                add(sentence[:end])
                sentence = sentence[end:]
            add(sentence)
    if current:
        parts.append(current)
    assert "".join(parts) == text and all(count(p) <= limit for p in parts)
    return parts


def api(route, body=None):
    req = Request("http://127.0.0.1:11434/api/" + route,
                  None if body is None else json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=900) as response:
        return json.load(response)


def metadata():
    info = api("show", {"model": MODEL})
    installed = next(m for m in api("tags")["models"] if m["name"] == MODEL)
    return dict(model=MODEL, digest=installed["digest"], version=api("version")["version"],
                quantization=info["details"]["quantization_level"],
                max_context=info["model_info"]["gemma3.context_length"], options=OPTIONS)


def generate(stage, prompt, source, output_limit, log):
    message = prompt + "\n\n" + source.strip()
    # Reserve space for Gemma's chat template, BOS and the generated summary.
    if count(message) + 32 + output_limit > OPTIONS["num_ctx"]:
        raise ValueError("Prompt exceeds budget")
    start = perf_counter()
    response = api("generate", dict(model=MODEL, prompt=message, stream=False,
                                   options=dict(OPTIONS, num_predict=output_limit)))
    summary = response["response"].strip()
    if not summary or response.get("done_reason") != "stop":
        raise RuntimeError(f"{stage}: incomplete output. Check num_predict and prompt.")
    actual = response["prompt_eval_count"]
    if abs(actual - count(message)) > 32:
        raise RuntimeError(f"Check tokenizer or truncation: {actual} vs {count(message)}")
    log.append(dict(stage=stage, prompt=prompt, source=source, summary=summary,
                    num_predict=output_limit, input_tokens=actual,
                    output_tokens=response["eval_count"], seconds=perf_counter()-start))
    print(f"\n{stage} ({actual} input tokens, {log[-1]['seconds']:.1f}s)\n{summary}", flush=True)
    return summary


def summarize(text, size, log):
    if size == 0:
        # Give the baseline the largest safe prefix, independent of Map size.
        budget = OPTIONS["num_ctx"] - count(FINAL) - 48 - FINAL_LIMIT
        prefix = text[:prefix_end(text, budget)]
        return generate("Baseline", FINAL, prefix, FINAL_LIMIT, log)

    pieces = chunks(text, size)
    summaries = [generate(f"Map {i}/{len(pieces)}", MAP, part, 224, log)
                 for i, part in enumerate(pieces, 1)]
    budget = OPTIONS["num_ctx"] - count(REDUCE) - 48 - FINAL_LIMIT
    while count("\n\n".join(summaries)) > budget:
        groups = []
        for summary in summaries:
            if not groups or count(groups[-1] + "\n\n" + summary) > budget:
                groups.append(summary)
            else:
                groups[-1] += "\n\n" + summary
        if len(groups) >= len(summaries):
            raise ValueError("Context too small to merge summaries")
        summaries = [generate("Intermediate Reduce", REDUCE, group, FINAL_LIMIT, log)
                     for group in groups]
    return generate("Final Reduce", REDUCE, "\n\n".join(summaries), FINAL_LIMIT, log)


