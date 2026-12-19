"""Offline checks. Mocked summaries never enter results/."""
import unittest
from compare import candidates
from unittest.mock import patch
from pipeline import ROOT, chunks, count, summarize, OPTIONS
from metrics import rouge


class ProjectTests(unittest.TestCase):
    def test_length_matching(self):
        choices = candidates("First claim. Middle point. Final claim.")
        self.assertEqual(choices[4], "First claim. Final claim.")
        self.assertEqual(set(choices), {2, 4, 6})
        for n, summary in choices.items():
            self.assertEqual(len(summary.split()), n)

    def test_booksum(self):
        full = (ROOT/"data/chapter.txt").read_text(encoding="utf8")
        demo = (ROOT/"data/demo.txt").read_text(encoding="utf8")
        self.assertIn(demo, full)
        self.assertGreater(count(full), 2 * OPTIONS["num_ctx"])
        for text, limit, n in [(full, 512, 22), (full, 1024, 10), (full, 2048, 5),
                               (demo, 384, 6), (demo, 512, 3)]:
            parts = chunks(text, limit)
            self.assertEqual(len(parts), n)
            self.assertEqual("".join(parts), text)
            self.assertLessEqual(max(map(count, parts)), limit)

    def test_long_sentence(self):
        text = "İstanbul örnek " * 100
        self.assertEqual("".join(chunks(text, 12)), text)

    def test_scores(self):
        scores = rouge("one two three", "one three two")
        self.assertEqual(scores["ROUGE-1"], 1)
        self.assertEqual(scores["ROUGE-2"], 0)
        self.assertAlmostEqual(scores["ROUGE-L"], 2/3)
        self.assertAlmostEqual(rouge("x x x", "x")["ROUGE-1"], 0.5)

    @patch("pipeline.api")
    def test_workflow(self, api):
        def fake(route, body):
            self.assertEqual(body["model"], "gemma3:4b-it-qat")
            return dict(response="Test", done_reason="stop", eval_count=1,
                        prompt_eval_count=count(body["prompt"])+9)
        api.side_effect = fake
        text = (ROOT/"data/chapter.txt").read_text(encoding="utf8")
        log = []
        with patch("builtins.print"):
            summarize(text, 0, log)
            summarize(text, 2048, log)
        self.assertLess(len(log[0]["source"]), len(text))
        self.assertEqual(len(log), 7)
        self.assertEqual(log[-1]["source"].count("Test"), 5)


if __name__ == "__main__":
    unittest.main()
