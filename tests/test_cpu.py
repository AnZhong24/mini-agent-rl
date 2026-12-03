"""CPU-only tests (no torch / vllm needed): python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentrl.data import parse_gsm8k_gold  # noqa: E402
from agentrl.metrics import percentile, rollout_stats  # noqa: E402
from agentrl.reward import compute_reward, extract_answer, normalize_number  # noqa: E402
from agentrl.rollout import Sample  # noqa: E402


class TestReward(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_number("1,000"), "1000")
        self.assertEqual(normalize_number("$18.00"), "18")
        self.assertEqual(normalize_number(" 2.50 "), "2.5")
        self.assertEqual(normalize_number("-3"), "-3")

    def test_gold(self):
        self.assertEqual(parse_gsm8k_gold("blah <<2*3=6>>6\n#### 1,234"), "1234")

    def test_extract_strict(self):
        self.assertEqual(extract_answer("so \\boxed{1} wait \\boxed{18}"), "18")
        self.assertEqual(extract_answer("\\boxed{18 dollars}"), "18")
        self.assertEqual(extract_answer("\\boxed{$1,200}"), "1200")
        self.assertIsNone(extract_answer("the answer is 18"))

    def test_extract_lenient(self):
        self.assertEqual(extract_answer("3 apples, answer is 18.", strict=False), "18")
        self.assertIsNone(extract_answer("no numbers", strict=False))

    def test_reward(self):
        self.assertEqual(compute_reward("\\boxed{18}", "18"), 1.0)
        self.assertEqual(compute_reward("\\boxed{17}", "18"), 0.0)
        self.assertEqual(compute_reward("18", "18"), 0.0)
        self.assertEqual(compute_reward("18", "18", strict=False), 1.0)


class TestMetrics(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(percentile([1, 2, 3, 4, 5], 50), 3)
        self.assertEqual(percentile([], 90), 0.0)

    def test_stats(self):
        def s(r, n, fin="stop"):
            return Sample(0, [1, 2, 3], [0] * n, "", fin, r)
        groups = [[s(1, 10), s(0, 30)],            # mixed -> has signal
                  [s(0, 20), s(0, 40, "length")]]  # all zero -> no signal
        st = rollout_stats(groups, wall_seconds=2.0)
        self.assertAlmostEqual(st["accuracy"], 0.25)
        self.assertAlmostEqual(st["pass@group"], 0.5)
        self.assertAlmostEqual(st["zero_signal_group_frac"], 0.5)
        self.assertAlmostEqual(st["truncated_frac"], 0.25)
        self.assertEqual(st["gen_tokens"], 100)
        self.assertEqual(st["prompt_tokens"], 6)
        self.assertAlmostEqual(st["gen_tokens_per_s"], 50.0)
        self.assertAlmostEqual(st["long_tail_ratio"], 40 / 25)


class TestAgentPieces(unittest.TestCase):
    def test_extract_code(self):
        from agentrl.agent_rollout import extract_code
        self.assertEqual(extract_code("hi <python>\nprint(1)\n</python>"), "print(1)")
        self.assertEqual(extract_code("<python>a</python> x <python>b</python>"), "b")
        self.assertIsNone(extract_code("no tool here </python>"))

    def test_sandbox(self):
        from agentrl.sandbox import ToolExecutor, run_python
        self.assertEqual(run_python("print(3*12+5)").output, "41")
        r = run_python("1/0")
        self.assertFalse(r.ok)
        self.assertIn("ZeroDivisionError", r.output)
        r = run_python("while True: pass", timeout=1.0)
        self.assertFalse(r.ok)
        self.assertIn("Timeout", r.output)
        self.assertIn("no output", run_python("x = 1").output)
        self.assertEqual(run_python("x = 6\nx * 7").output, "42")       # notebook-style last expr
        self.assertEqual(run_python("x = 6\nprint(x)").output, "6")      # no double print
        outs = ToolExecutor(parallel=True).run_batch(["print(1)", "print(2)"])
        self.assertEqual([o.output for o in outs], ["1", "2"])
        outs = ToolExecutor(parallel=True, backend="process", max_workers=2).run_batch(["print(3)", "4"])
        self.assertEqual([o.output for o in outs], ["3", "4"])

    def test_prompt_sampler_deterministic(self):
        from agentrl.utils import PromptSampler
        a, b = PromptSampler(100, 32, seed=0), PromptSampler(100, 32, seed=0)
        self.assertEqual(a.batch(5), b.batch(5))
        seen = [i for s in range(3) for i in a.batch(s)]
        self.assertEqual(len(set(seen)), 96)  # no repeats within an epoch


if __name__ == "__main__":
    unittest.main()
