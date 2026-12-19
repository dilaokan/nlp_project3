"""A1: remove one line from an in-memory copy, keeping pipeline.py intact."""
import inspect
import difflib
import pipeline
from main import PRIMARY_SIZE


def demonstrate():
    if not __debug__:
        raise RuntimeError("Run without -O so that the coverage assertion is active.")
    text = (pipeline.ROOT/"data/chapter.txt").read_text(encoding="utf8")
    original = inspect.getsource(pipeline.chunks)
    line = "            add(paragraph)\n"
    assert original.count(line) == 1
    edited = original.replace(line, "")
    print("".join(difflib.unified_diff(original.splitlines(True), edited.splitlines(True),
                                       fromfile="original", tofile="in-memory copy", n=2)))
    chunks = pipeline.chunks(text, PRIMARY_SIZE)
    print("Original:", len(chunks), "chunks, full coverage:", "".join(chunks) == text)
    scope = {"re": pipeline.re, "count": pipeline.count, "prefix_end": pipeline.prefix_end}
    exec(compile(edited, "<A1 copy>", "exec"), scope)
    try:
        scope["chunks"](text, PRIMARY_SIZE)
    except AssertionError as error:
        frame = error.__traceback__.tb_next.tb_frame
        parts = frame.f_locals["parts"]
        print("Edited: AssertionError (coverage check)")
        print("Chunks:", len(parts), "full coverage:", "".join(parts) == text)
        print("Missing characters:", len(text) - len("".join(parts)))
    else:
        raise RuntimeError("The edited version unexpectedly passed.")


if __name__ == "__main__":
    demonstrate()
