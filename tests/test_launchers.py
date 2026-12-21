"""Check the public Bash entry points without importing PyTorch or starting workers."""

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "cocotasks": ("tdod.json", 14, set()),
    "coco": ("tdod_coco.json", 1144, {"--load_word_full"}),
    "lvis": ("tdod_lvis.json", 1496, {"--load_word_full", "--load_full"}),
}
MODELS = {"noun": "noun", "pronoun": "pronoun", "distill": "distillation"}


def launch(script, *args):
    # NUL delimiters preserve whitespace in paths, including accidental shell arguments.
    return subprocess.run(
        ["bash", "-c", r"""
        python() { printf '%s\0' "$@"; }
        NPROC_PER_NODE=1
        source "$0" "$@"
        """, str(script), *args],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


class LaunchTests(unittest.TestCase):
    def check_command(self, script, dataset, model, mask, *args):
        result = launch(script, *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = result.stdout.rstrip("\0").split("\0")
        self.assertEqual(argv.count("main.py"), 1)
        self.assertIn("--nproc_per_node=1", argv)
        self.assertFalse(any("[" in arg or not arg.strip() for arg in argv))
        config, _, flags = DATASETS[dataset]
        self.assertEqual(argv[argv.index("--dataset_config") + 1], "configs/" + config)
        self.assertEqual(set(argv) & {"--load_word_full", "--load_full"}, flags)
        self.assertEqual("--mask_model" in argv, mask)
        self.assertEqual("--verb_noun_input" in argv, model == "noun")
        self.assertEqual("--cluster" in argv, model == "distill")
        return argv

    def test_training_and_evaluation(self):
        for dataset, (config, count, _) in DATASETS.items():
            cfg = json.loads((ROOT / "configs" / config).read_text())
            self.assertEqual(len(cfg["combine_datasets_val"]), count)
            for model, directory in MODELS.items():
                for mask in (False, True):
                    name = model + ("_mask" if mask else "")
                    folder = Path("scripts") / directory
                    script = folder / (name + "_" + dataset + ".sh")
                    distill = model == "distill" and not mask
                    args = ["detector file.pth"] if mask else []
                    if distill:
                        args = ["student.pth", "teacher.pth"]
                    with self.subTest(script=script):
                        argv = self.check_command(script, dataset, model, mask, *args)
                        self.assertNotIn("--eval", argv)
                        self.assertEqual("--distillation" in argv, distill)
                        if distill:
                            self.assertEqual(argv[argv.index("--load") + 1], args[0])
                            self.assertEqual(argv[argv.index("--load_noun") + 1], args[1])
                        if mask:
                            self.assertEqual(argv[argv.index("--frozen_weights") + 1], args[0])
                    script = folder / ("eval_" + name + ".sh")
                    with self.subTest(script=script, dataset=dataset):
                        argv = self.check_command(script, dataset, model, mask, dataset, "my file.pth")
                        self.assertIn("--eval", argv)
                        self.assertNotIn("--distillation", argv)
                        self.assertNotIn("--load_noun", argv)
                        self.assertEqual(argv[argv.index("--load") + 1], "my file.pth")

    def test_forward_overrides_after_defaults(self):
        result = launch(
            "scripts/distillation/eval_distill_mask.sh", "lvis", "model.pth",
            "--dataset_config", "my subset.json", "--num_workers", "0",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = result.stdout.rstrip("\0").split("\0")
        self.assertEqual(argv[-4:], ["--dataset_config", "my subset.json", "--num_workers", "0"])

    def test_invalid_inputs_do_not_launch(self):
        for script, args in (
            ("eval_distill.sh", ["unknown", "model.pth"]),
            ("eval_distill_mask.sh", ["lvis"]),
            ("distill_lvis.sh", ["student.pth"]),
            ("distill_mask_coco.sh", []),
        ):
            with self.subTest(script=script):
                result = launch("scripts/distillation/" + script, *args)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
