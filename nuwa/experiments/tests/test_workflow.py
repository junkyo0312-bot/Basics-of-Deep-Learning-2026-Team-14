"""ML 계산은 가짜 backend로 대체하고 실제 실행/저장/검사 흐름을 검증합니다."""

import argparse
import copy
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from .. import common, evaluate_test, improve, ofp, references, reproduce


class WorkflowChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.base = self.root / "base.pth"
        self.base.write_bytes(b"FAKE baseline: protocol test only")
        self.config = self.root / "model.py"
        self.config.write_text("model = {}\n")
        self.data = self.root / "data"
        (self.data / "annotations").mkdir(parents=True)
        (self.data / "data").mkdir()
        for split, ids in (("train", [1, 2]), ("val", [3]), ("test", [4, 5])):
            dataset = {
                "categories": [{"id": 1, "name": "horse"}, {"id": 2, "name": "cat"}],
                "images": [{"id": i, "file_name": str(i) + ".jpg"} for i in ids],
                "annotations": [{"id": i, "image_id": i, "category_id": 2 if i == 5 else 1,
                                 "keypoints": [1, 1, 2], "num_keypoints": 1} for i in ids],
            }
            common.write_json(self.data / "annotations" / ("ap10k-" + split + "-split1.json"), dataset)
            for i in ids:
                (self.data / "data" / (str(i) + ".jpg")).write_bytes(b"FAKE image")
        self.settings = dict(reproduce.DEFAULTS, checkpoint=str(self.base), config=str(self.config),
                             data_root=str(self.data), device="cpu")
        self.calls = []
        self.factory_calls = []
        self.mismatch = False

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def value(command, name):
        return command[command.index(name) + 1]

    def anchor(self, directory, smoke=False):
        directory.mkdir(parents=True)
        (directory / "anchor.pth").write_bytes(b"FAKE anchor: no model tensors")
        common.write_json(directory / "anchor_report.json", {
            "stage": "NuWa-SKP-anchor", "species": ["horse"], "split": 1,
            "config_path": str(self.config), "base_checkpoint": str(self.base),
            "base_checkpoint_sha256": common.sha256(self.base), "source_mask_step": 0,
            "source_smoke_test": smoke, "source_mask_val_ap": 0.42,
        })
        common.write_json(directory / "run_config.json", self.settings)
        return directory / "anchor.pth"

    def backend(self, command, collector=None, importance=None):
        command = list(command)
        self.calls.append(command)
        if command[0] in ("prepare", "check-model"):
            return
        out = Path(self.value(command, "--out-dir"))
        if command[0] == "anchor":
            self.anchor(out, "--smoke-test" in command)
            return
        out.mkdir(parents=True)
        if command[0] == "prune":
            strategy = self.value(command, "--strategy")
            if collector is not None:
                scores, _, metadata = collector(
                    None, "FAKE same model", SimpleNamespace(strategy=strategy),
                    ["horse"], 1, [4, 4], self.root / "unused",
                )
                kept = sorted(sorted(range(16), key=lambda i: -scores[0][i])[:8])
            else:
                metadata = {"importance": "activation"}
                kept = list(range(8))
            report = {
                "source_anchor_sha256": common.sha256(Path(self.value(command, "--anchor"))),
                "target_pruning_rate": float(self.value(command, "--pruning-rate")),
                "anchor_hidden_sizes": [16, 16], "hidden_sizes": [8, 8],
                "after_attention_profile": {"pose_macs": 123}, "attention": [{"qk_dim": 8}],
                "attention_svd_applied": True, "mlp_strategy": strategy,
                "calibration": metadata,
                "mlp": [{"kept_indices": kept}, {"kept_indices": kept}],
            }
            common.write_json(out / "ofp_report.json", report)
            (out / "edge.pth").write_bytes(b"FAKE pruned model")
            return report
        if command[0] == "compare":
            summary = [{"model": "baseline", "AP": 42.0}, {"model": "skp_anchor", "AP": 42.0}]
            start = command.index("--edge") + 1
            for item in command[start:]:
                if item.startswith("--"):
                    break
                summary.append({"model": item.split("=", 1)[0], "AP": 42.0})
            common.write_json(out / "comparison.json", {
                "status": "complete", "summary": summary,
                "protocol": {"split": self.value(command, "--split") if "--split" in command else "val"},
            })
            (out / "comparison.md").write_text("Synthetic protocol fixture. No accuracy was measured.\n")
            return summary
        self.fail("Unexpected main command")

    def crops(self, settings):
        return {"metadata": {"source_split": "train", "species": ["horse"], "split_id": 1,
                             "ranking_crops": 187, "calibration_crops": 128}}

    def factory(self, fixed, importance, shared, feature_directory):
        def collector(cfg, model, args, species, split_id, token_counts, directory, train_loader=None):
            self.factory_calls.append((importance, args.strategy))
            self.assertEqual(args.strategy, "optimize")
            if not shared:
                shared["paths"] = [Path(feature_directory) / (str(i) + ".npy") for i in range(2)]
                for file in shared["paths"]:
                    file.write_bytes(b"FAKE feature")
            metadata = {
                "importance": importance, "annotation_sha256": "same annotations",
                "ranking_dataset_indices": [0, 1], "calibration_dataset_indices": [0, 1],
                "ranking_input_sha256": "same inputs", "calibration_input_sha256": "same calibration",
                "scoring_model_sha256": "same model", "tokens_per_block": [4, 4],
            }
            if self.mismatch and importance == "taylor":
                metadata["calibration_input_sha256"] = "different input"
            values = list(range(16)) if importance == "activation" else list(reversed(range(16)))
            return [values.copy(), values.copy()], shared["paths"], metadata
        return collector

    def improve_run(self, out, diagnostic=False):
        anchor = self.anchor(self.root / "input")
        settings = dict(improve.DEFAULTS, checkpoint=str(self.base), config=str(self.config),
                        data_root=str(self.data), device="cpu")
        return improve.execute(settings, anchor, out, diagnostic=diagnostic, backend=self.backend,
                               crop_collector=self.crops, collector_factory=self.factory,
                               numerical_check=lambda: None, digest=lambda model: "same model")

    def test_reproduce_passes_explicit_settings_and_exports_reference(self):
        out = self.root / "reproduction"
        reproduce.execute(self.settings, out, backend=self.backend)
        self.assertEqual([c[0] for c in self.calls], ["prepare", "check-model", "anchor", "prune", "compare"])
        self.assertEqual(self.value(self.calls[2], "--checkpoint"), str(self.base))
        self.assertEqual(self.value(self.calls[2], "--steps"), "10000")
        ref = common.read_json(out / "anchor_reference.json")
        self.assertEqual(ref["anchor_sha256"], common.sha256(out / "anchor/anchor.pth"))
        self.assertEqual(ref["source_mask_step"], 0)
        self.assertFalse(ref["external_target_reproduced"])
        self.assertEqual(common.read_json(out / "state.json")["status"], "complete")

    def test_register_existing_does_not_run_skp_or_copy_weights(self):
        legacy = self.root / "legacy"
        anchor = self.anchor(legacy / "anchor")
        before = anchor.read_bytes()
        out = self.root / "registered"
        reproduce.execute(self.settings, out, from_run=legacy, backend=self.backend)
        self.assertEqual(self.calls, [])
        self.assertEqual(anchor.read_bytes(), before)
        self.assertEqual(list(out.glob("*.pth")), [])
        self.assertTrue((out / "anchor_reference.json").is_file())

    def test_improve_reuses_anchor_and_never_invokes_training(self):
        out = self.root / "improvement"
        self.improve_run(out)
        self.assertEqual([c[0] for c in self.calls], ["prune", "prune", "compare"])
        self.assertEqual(len(self.factory_calls), 2)
        self.assertTrue(common.read_json(out / "matched_conditions.json")["passed"])
        self.assertTrue(common.read_json(out / "experiment_result.json")["completed"])
        self.assertFalse((out / "anchor").exists())

    def test_diagnostic_reuses_scores_and_preserves_real_strategy(self):
        out = self.root / "diagnostic"
        self.improve_run(out, diagnostic=True)
        self.assertEqual([c[0] for c in self.calls], ["prune"] * 4 + ["compare"])
        self.assertEqual([self.value(c, "--strategy") for c in self.calls[:4]],
                         ["prune", "optimize", "prune", "optimize"])
        self.assertEqual(len(self.factory_calls), 2)
        matched = common.read_json(out / "matched_conditions.json")
        self.assertTrue(matched["same_neurons_within_each_before_after_pair"])

    def test_mismatch_stops_before_evaluation_and_records_failure(self):
        self.mismatch = True
        out = self.root / "mismatch"
        with self.assertRaises(ValueError):
            self.improve_run(out)
        self.assertNotIn("compare", [c[0] for c in self.calls])
        self.assertEqual(common.read_json(out / "state.json")["status"], "failed")
        self.assertFalse((out / "experiment_result.json").exists())

    def test_reference_rejects_modified_anchor(self):
        anchor = self.anchor(self.root / "input")
        reference = self.root / "reference.json"
        references.export_reference(anchor, reference, self.settings)
        anchor.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "변경"):
            references.resolve_reference(reference, self.settings)

    def test_reference_rejects_other_base_and_smoke_anchor(self):
        anchor = self.anchor(self.root / "input", smoke=True)
        with self.assertRaisesRegex(ValueError, "smoke"):
            references.resolve_reference(anchor, self.settings)
        self.base.write_bytes(b"different baseline")
        with self.assertRaisesRegex(ValueError, "원본 가중치"):
            references.resolve_reference(anchor, self.settings, allow_smoke=True)

    def test_existing_output_is_not_overwritten(self):
        out = self.root / "existing"
        out.mkdir()
        (out / "keep.txt").write_text("keep")
        with self.assertRaises(FileExistsError):
            reproduce.execute(self.settings, out, backend=self.backend)
        self.assertEqual((out / "keep.txt").read_text(), "keep")
        self.assertEqual(self.calls, [])

    def test_dry_run_does_not_create_output_or_need_torch(self):
        out = self.root / "dry"
        reproduce.execute(self.settings, out, dry_run=True, backend=self.backend)
        self.assertFalse(out.exists())
        self.assertEqual(self.calls, [])

    def test_prepare_test_subset_and_overlap_guard(self):
        destination, counts = evaluate_test.prepare_test_subset(self.data, ["horse"], 1)
        self.assertEqual(counts["raw_animal_annotations"], 1)
        self.assertEqual(counts["official_train_val_image_overlap"], 0)
        self.assertEqual(len(common.read_json(destination)["images"]), 1)
        source = self.data / "annotations/ap10k-test-split1.json"
        test = common.read_json(source)
        test["images"][0] = {"id": 1, "file_name": "1.jpg"}
        test["annotations"][0]["image_id"] = 1
        common.write_json(source, test)
        with self.assertRaisesRegex(ValueError, "겹칩니다"):
            evaluate_test.prepare_test_subset(self.data, ["horse"], 1)

    def test_existing_test_subset_is_not_overwritten(self):
        target = self.data / "annotations/species/horse/ap10k-test-split1.json"
        common.write_json(target, {"manual": "do not overwrite"})
        with self.assertRaises(FileExistsError):
            evaluate_test.prepare_test_subset(self.data, ["horse"], 1)
        self.assertEqual(common.read_json(target), {"manual": "do not overwrite"})

    def test_test_evaluation_only_calls_test_compare(self):
        out = self.root / "validation"
        self.improve_run(out)
        self.calls.clear()
        test_out = self.root / "test_evaluation"
        evaluate_test.execute(out, test_out, backend=self.backend)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][0], "compare")
        self.assertEqual(self.value(self.calls[0], "--split"), "test")
        self.assertIn("--ann-file", self.calls[0])
        self.assertTrue(common.read_json(test_out / "experiment_result.json")["completed"])

    def test_collector_connection_restores_on_exception(self):
        original = object()
        replacement = object()
        module = SimpleNamespace(collect_training_features=original,
                                 get_args_parser=lambda: argparse.ArgumentParser())
        def failing_main(command):
            self.assertIs(module.collect_training_features, replacement)
            raise RuntimeError("intentional test failure")
        entry = SimpleNamespace(main=failing_main)
        with patch("importlib.import_module", side_effect=lambda name: entry if name == "main" else module):
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                ofp.run_main_with_collector(["prune"], replacement)
        self.assertIs(module.collect_training_features, original)

    def test_cli_help_works_without_dataset_or_gpu(self):
        for module in ("reproduce", "improve", "evaluate_test"):
            result = subprocess.run([sys.executable, "-m", "nuwa.experiments." + module, "--help"],
                                    cwd=common.PROJECT_ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
