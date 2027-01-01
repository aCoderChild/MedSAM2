"""Dependency-light regression tests for the descriptive research layout.

Run from the repository root:
    python -m unittest discover -s tests -p test_research_layout.py
"""

import ast
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ResearchLayoutTests(unittest.TestCase):
    def test_all_migrated_paths_exist(self):
        mapping = (ROOT / "docs/RESEARCH_CODE_MAP.md").read_text()
        entries = re.findall(
            r"\| (experiments/[^| ]+|tools/[^| ]+) \| \[([^]]+)\]\(\.\./[^)]+\) \|",
            mapping,
        )
        self.assertGreater(len(entries), 50)
        for previous, current in entries:
            with self.subTest(previous=previous):
                # The former pilot README is replaced by a new index at the same path.
                if previous != "experiments/representation/README.md":
                    self.assertFalse((ROOT / previous).exists())
                self.assertTrue((ROOT / current).is_file())

    def test_source_paths_in_experiment_scripts(self):
        # Historical archive member names are the sole intentional exception.
        for source in (ROOT / "experiments").rglob("*.py"):
            text = source.read_text()
            ast.parse(text, filename=str(source))
            for reference in re.findall(r"experiments/[\w./-]+\.(?:py|json)", text):
                if (
                    source.name == "audit_frame_timeline.py"
                    and reference == "experiments/native/phase_iii1_train.py"
                ):
                    continue
                with self.subTest(source=source.name, reference=reference):
                    self.assertTrue((ROOT / reference).is_file())

    def test_stable_configurations(self):
        source = ROOT / "experiments/video_propagation/feature_adapters.py"
        tree = ast.parse(source.read_text())
        descriptions = next(
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "ADAPTER_DESCRIPTIONS"
                for t in node.targets
            )
        )
        self.assertEqual(
            set(ast.literal_eval(descriptions)),
            {
                "M0_native",
                "M1_identity",
                "M2_coarse",
                "M3_multiscale",
                "M3a_pre",
                "M4_white",
            },
        )
        for config in (ROOT / "experiments/representation").glob("*.json"):
            json.loads(config.read_text())


if __name__ == "__main__":
    unittest.main()
