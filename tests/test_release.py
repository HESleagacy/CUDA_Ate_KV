import ast
import hashlib
import json
from pathlib import Path
import sys
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from analyze import collect, encode
from confirm import BLOCKS, runner_text
from plot import render


class ReleaseTest(unittest.TestCase):
    def test_verbatim_records(self):
        raw = ROOT / "results/raw"
        index = json.loads((raw / "provenance.json").read_text())
        for run, info in index.items():
            for name, digest in info["verbatim_files"].items():
                self.assertEqual(hashlib.sha256((raw / run / name).read_bytes()).hexdigest(), digest)

    def test_results_and_figure(self):
        rows = collect()
        self.assertEqual(len(rows), 14)
        self.assertEqual(encode(rows), (ROOT / "results/processed/metrics.csv").read_text())
        records = {(r["run"], r["workload"], r["variant"]): r for r in rows}
        for run in ("screen", "reverse"):
            a, b = [records[run, "long_c32", arm] for arm in ("off", "default")]
            self.assertEqual((a["completed"], b["completed"]), (96, 96))
            self.assertEqual((a["preemptions"], b["preemptions"]), (0, 3))
            self.assertEqual((a["kv_tokens"], b["kv_tokens"]), (131680, 124512))
            self.assertLess(abs(b["output_tok_s"] / a["output_tok_s"] - 1), .05)
            self.assertLess(b["p95_e2e_ms"], a["p95_e2e_ms"])
        svg = render(rows)
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (ROOT / "results/figures/summary.svg").read_text())

    def test_embedded_launcher(self):
        notebook = json.loads((ROOT / "notebooks/reproduce.ipynb").read_text())
        cell = notebook["cells"][1]
        self.assertIsNone(cell["execution_count"])
        self.assertEqual(cell["outputs"], [])
        text = "".join(cell["source"])
        compile(text, "reproduce.ipynb", "exec")
        tree = ast.parse(text)
        assignment = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "sources" for t in n.targets))
        for name, embedded in ast.literal_eval(assignment.value).items():
            path = ROOT / "requirements.txt" if name == "requirements.txt" else ROOT / "benchmarks" / name
            self.assertEqual(embedded, path.read_text())
        original = (ROOT / "benchmarks/bench.py").read_bytes()
        for name, _, _, work in BLOCKS:
            compile(runner_text(original, work), name, "exec")
