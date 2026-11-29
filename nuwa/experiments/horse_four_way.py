"""Drive에 저장된 horse 실행 코드. 마지막 호출만 명시적 CLI로 변경."""

import sys, copy, gc, hashlib, json, tempfile, time, unittest

from pathlib import Path

from numbers import Integral

import numpy as np

from nuwa.experiments.common import (
    call_main, new_output, path, portable, print_commands,
    read_json, run_guarded, sha256, source_hashes, write_json
)

from nuwa.experiments.data import collect_fixed_train_crops

from nuwa.experiments.references import apply_reference, resolve_reference

SEQ_TARGET = "original_local_fc2_on_current_prefix_post_gelu_features"

INPUT_KEYS = (
    "source_split", "species", "split_id", "seed", "batch_size",
    "train_animals", "ranking_crops", "calibration_crops",
    "annotation_sha256", "ranking_dataset_indices",
    "calibration_dataset_indices", "ranking_input_sha256",
    "calibration_input_sha256"
)

def seq_plan(anchor_widths, final_widths, entries):
    if (
        not anchor_widths
        or len(anchor_widths) != len(final_widths)
        or len(entries) != len(anchor_widths)
    ):
        raise ValueError("모든 블록의 기존 MLP 선택 기록이 필요합니다.")

    result = []

    for index, (old, new, entry) in enumerate(
        zip(anchor_widths, final_widths, entries)
    ):
        if any(
            isinstance(x, bool) or not isinstance(x, Integral)
            for x in (old, new)
        ):
            raise ValueError("MLP 폭은 정수여야 합니다.")

        if not 0 < new <= old or entry.get("block") != index:
            raise ValueError("MLP 블록 순서 또는 폭이 잘못되었습니다.")

        kept = entry.get("kept_indices")

        if (
            not isinstance(kept, list)
            or len(kept) != new
            or any(
                isinstance(x, bool) or not isinstance(x, Integral)
                for x in kept
            )
            or kept != sorted(set(kept))
            or min(kept) < 0
            or max(kept) >= old
        ):
            raise ValueError("유효한 고정 뉴런 인덱스가 필요합니다.")

        if (
            entry.get("hidden_before") != old
            or entry.get("hidden_after") != new
        ):
            raise ValueError("선택 기록과 모델 폭이 다릅니다.")

        result.append(list(kept))

    return result

def seq_fit_fc2(features, original_weight, kept, solver=None):
    import numpy as np

    h = np.asarray(features)
    w = np.asarray(original_weight)

    if (
        h.ndim != 2
        or w.ndim != 2
        or h.shape[1] != w.shape[1]
        or not h.shape[0]
    ):
        raise ValueError("FC2 특징과 가중치 차원이 다릅니다.")

    if not np.isfinite(h).all() or not np.isfinite(w).all():
        raise ValueError("특징/가중치에 NaN 또는 Inf가 있습니다.")

    if solver is None:
        from nuwa.method.pruning import compensate_fc2
        solver = compensate_fc2

    # 기존 solver 그대로 사용:
    # 목표 Y = 현재 특징 H @ 원래 FC2 가중치 W.T
    fitted, diagnostics = solver(h, w, kept)

    if (
        fitted.shape != (w.shape[0], len(kept))
        or not np.isfinite(fitted).all()
    ):
        raise ValueError("FC2 보정 결과가 유효하지 않습니다.")

    return fitted, dict(
        diagnostics,
        reconstruction_target=SEQ_TARGET,
    )

class SeqCaptured(Exception):
    """현재 FC2 직전에서 forward를 중단하기 위한 내부 신호."""

def seq_capture(model, batches, block_index, destination, forward=None):
    import numpy as np
    import torch

    if forward is None:
        from nuwa.model.vit import forward_heatmaps
        forward = forward_heatmaps

    if not batches:
        raise ValueError("보정 crop이 없습니다.")

    block = model.backbone.blocks[block_index]
    width = block.mlp.fc2.in_features
    parameter = block.mlp.fc2.weight
    destination = Path(destination)

    if destination.exists():
        raise FileExistsError(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)

    modes = [(module, module.training) for module in model.modules()]
    array = None
    handle = None
    completed = False
    captured = []
    digest = hashlib.sha256()
    tokens = None

    def capture(module, inputs):
        value = inputs[0]

        if (
            value.ndim != 3
            or value.shape[0] != 1
            or value.shape[-1] != width
        ):
            raise ValueError("특징은 [1, tokens, anchor_width]여야 합니다.")

        if not torch.isfinite(value).all().item():
            raise ValueError("prefix 특징에 NaN/Inf가 있습니다.")

        captured.append(
            value.detach().float().cpu().contiguous().numpy().copy()
        )
        raise SeqCaptured()

    try:
        model.eval()
        handle = block.mlp.fc2.register_forward_pre_hook(capture)

        with torch.no_grad():
            for index, batch in enumerate(batches):
                captured.clear()
                image = batch["img"]

                if image.shape[0] != 1:
                    raise ValueError("보정 batch는 1이어야 합니다.")

                try:
                    forward(
                        model,
                        image.to(
                            device=parameter.device,
                            dtype=parameter.dtype,
                        ),
                    )
                except SeqCaptured:
                    pass

                if len(captured) != 1:
                    raise RuntimeError("현재 FC2가 정확히 한 번 실행되어야 합니다.")

                value = captured[0][0]

                if array is None:
                    tokens = value.shape[0]
                    array = np.lib.format.open_memmap(
                        destination,
                        mode="w+",
                        dtype=np.float32,
                        shape=(len(batches), tokens, width),
                    )

                if value.shape != (tokens, width):
                    raise ValueError("crop마다 토큰/채널 수가 다릅니다.")

                array[index] = value
                digest.update(
                    str((index, value.shape, str(value.dtype))).encode()
                )
                digest.update(value.tobytes())

                if (
                    index == 0
                    or (index + 1) % 25 == 0
                    or index + 1 == len(batches)
                ):
                    print(
                        f"  보정 특징 {index + 1}/{len(batches)}",
                        flush=True,
                    )

        completed = True

        return {
            "feature_sha256": digest.hexdigest(),
            "calibration_crops": len(batches),
            "tokens": int(tokens),
            "feature_width": int(width),
            "feature_position": "fc2_input_in_eval_mode",
        }

    finally:
        if handle is not None:
            handle.remove()

        for module, training in modes:
            module.training = training

        if array is not None:
            try:
                array.flush()
            finally:
                array._mmap.close()

        if not completed:
            destination.unlink(missing_ok=True)

def seq_replace(model, block_index, kept, feature_path):
    import numpy as np
    import torch

    from nuwa.model.vit import _linear_like

    mlp = model.backbone.blocks[block_index].mlp
    old_width = mlp.fc1.out_features

    if len(kept) == old_width:
        return {
            "block": block_index,
            "hidden_before": old_width,
            "hidden_after": old_width,
            "kept_indices": list(kept),
            "compensated": False,
        }

    features = np.load(feature_path, mmap_mode="r")

    try:
        fitted, diagnostics = seq_fit_fc2(
            features.reshape(-1, old_width),
            mlp.fc2.weight.detach().cpu().numpy(),
            kept,
        )
    finally:
        features._mmap.close()

    with torch.no_grad():
        fc1 = _linear_like(
            mlp.fc1, mlp.fc1.in_features, len(kept)
        )
        fc2 = _linear_like(
            mlp.fc2, len(kept), mlp.fc2.out_features
        )
        indices = torch.tensor(
            kept,
            device=mlp.fc1.weight.device,
            dtype=torch.long,
        )

        fc1.weight.copy_(
            mlp.fc1.weight.index_select(0, indices)
        )
        if fc1.bias is not None:
            fc1.bias.copy_(
                mlp.fc1.bias.index_select(0, indices)
            )

        fc2.weight.copy_(
            torch.from_numpy(fitted).to(fc2.weight)
        )
        if fc2.bias is not None:
            fc2.bias.copy_(mlp.fc2.bias)

        fc1.train(mlp.fc1.training)
        fc2.train(mlp.fc2.training)
        fc1.requires_grad_(False)
        fc2.requires_grad_(False)

        mlp.fc1, mlp.fc2 = fc1, fc2

    return dict(
        diagnostics,
        block=block_index,
        hidden_before=old_width,
        hidden_after=len(kept),
        kept_indices=list(kept),
        compensated=True,
    )

def seq_steps(
    model, plan, batches, work_dir,
    collect=None, replace=None, on_step=None, widths=None,
):
    if collect is None:
        collect = seq_capture
    if replace is None:
        replace = seq_replace
    if widths is None:
        from nuwa.model.vit import hidden_sizes
        widths = hidden_sizes

    initial = list(widths(model))

    if len(plan) != len(initial):
        raise ValueError("계획 블록 수가 모델과 다릅니다.")

    expected = list(initial)
    reports = []

    for index, kept in enumerate(plan):
        if list(widths(model)) != expected:
            raise RuntimeError("현재 prefix 구조가 순차 계획과 다릅니다.")

        print(
            f"\n순차 보정 MLP {index + 1}/{len(plan)}",
            flush=True,
        )

        if len(kept) == initial[index]:
            report = {
                "block": index,
                "hidden_before": initial[index],
                "hidden_after": initial[index],
                "kept_indices": list(kept),
                "compensated": False,
            }
        else:
            feature_path = (
                Path(work_dir) / f"sequential_block_{index:02d}.npy"
            )
            try:
                metadata = collect(
                    model, batches, index, feature_path
                )
                report = replace(
                    model, index, kept, feature_path
                )
                report["sequential_features"] = metadata
            finally:
                feature_path.unlink(missing_ok=True)

        expected[index] = len(kept)

        if list(widths(model)) != expected:
            raise RuntimeError("계획하지 않은 MLP 구조가 바뀌었습니다.")

        if report["kept_indices"] != list(kept):
            raise RuntimeError("고정 뉴런 선택이 바뀌었습니다.")

        reports.append(report)

        if on_step:
            on_step(reports)

    return reports

def seq_check_inputs(expected, actual):
    for key in INPUT_KEYS:
        if (
            key not in expected
            or key not in actual
            or expected[key] != actual[key]
        ):
            raise ValueError("기존 Activation과 crop 조건이 다릅니다: " + key)

    if actual["source_split"] != "train" or actual["batch_size"] != 1:
        raise ValueError("train crop / batch 1만 사용합니다.")

def seq_source_run(directory):
    directory = path(directory)

    saved = read_json(directory / "experiment_settings.json")
    comparison = read_json(directory / "comparison/comparison.json")

    if (
        comparison.get("status") != "complete"
        or comparison.get("protocol", {}).get("split") != "val"
    ):
        raise ValueError("완료된 validation 비교 폴더가 필요합니다.")

    if read_json(directory / "experiment_result.json").get("smoke_test") is not False:
        raise ValueError("정식 비교 결과가 필요합니다.")

    settings = saved["settings"]
    reference = resolve_reference(
        directory / "input_reference.json", settings
    )

    for key in ("anchor_sha256", "baseline_sha256", "config_sha256"):
        if saved.get(key) != reference[key]:
            raise ValueError("기존 실험 이후 입력이 바뀌었습니다: " + key)

    settings = apply_reference(settings, reference)
    report = read_json(directory / "activation/ofp_report.json")

    importance = report.get(
        "importance",
        report.get("calibration", {}).get("importance"),
    )
    if importance != "activation":
        raise ValueError("기존 Activation 모델이 필요합니다.")

    if (
        report.get("mlp_strategy") != "optimize"
        or report.get("smoke_test")
        or report.get("source_smoke_test")
    ):
        raise ValueError("정식 Activation + FC2 보정 결과가 필요합니다.")

    if report.get("source_anchor_sha256") != reference["anchor_sha256"]:
        raise ValueError("Activation과 anchor가 다릅니다.")

    if report.get("target_pruning_rate") != settings["pruning_rate"]:
        raise ValueError("압축률 기록이 일치하지 않습니다.")

    control = directory / "activation/edge.pth"
    models = [
        row for row in comparison.get("models", [])
        if row.get("label") == "activation"
    ]

    if len(models) != 1 or not models[0].get("source_sha256"):
        raise ValueError("기존 Activation 가중치 해시가 없습니다.")

    if sha256(control) != models[0]["source_sha256"]:
        raise ValueError("기존 Activation checkpoint가 바뀌었습니다.")

    expected_crops = read_json(directory / "fixed_crops_metadata.json")
    seq_check_inputs(expected_crops, report["calibration"])

    plan = seq_plan(
        report["anchor_hidden_sizes"],
        report["hidden_sizes"],
        report["mlp"],
    )

    if not report["calibration"].get("scoring_model_sha256"):
        raise ValueError("MHA 이후 모델 해시가 없습니다.")

    return {
        "directory": directory,
        "settings": settings,
        "reference": reference,
        "report": report,
        "control": control,
        "plan": plan,
        "expected_crops": expected_crops,
        "control_ap": models[0].get("ap"),
    }

def seq_comparison_command(source, output, device):
    s = source["settings"]

    return [
        "compare",
        "--checkpoint", str(path(s["checkpoint"])),
        "--anchor", str(path(s["anchor"])),
        "--config", str(path(s["config"])),
        "--data-root", str(path(s["data_root"])),
        "--species", *s["species"],
        "--split", "val",
        "--split-id", str(s["split_id"]),
        "--device", device,
        "--threads", str(s["threads"]),
        "--seed", str(s["seed"]),
        "--warmup", "10",
        "--repeats", "50",
        "--edge",
        "activation_global=" + str(source["control"]),
        "activation_sequential=" + str(
            path(output) / "activation_sequential/edge.pth"
        ),
        "--out-dir", str(path(output) / "comparison"),
    ]

def seq_check_weights(control, sequential):
    import torch

    old = control.state_dict()
    new = sequential.state_dict()

    if set(old) != set(new):
        raise RuntimeError("모델 state key가 다릅니다.")

    differences = {}

    for key in old:
        if old[key].shape != new[key].shape or old[key].dtype != new[key].dtype:
            raise RuntimeError("구조/dtype이 바뀌었습니다: " + key)

        if (
            key.startswith("backbone.blocks.")
            and key.endswith(".mlp.fc2.weight")
        ):
            differences[key] = float(
                (old[key] - new[key]).abs().max().item()
            )
        elif not torch.equal(old[key], new[key]):
            raise RuntimeError("FC2 외 가중치가 달라졌습니다: " + key)

    return differences

class SeqTorchChecks(unittest.TestCase):
    def setUp(self):
        import torch
        from torch import nn

        torch.manual_seed(13)
        torch.set_num_threads(1)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.fc1 = nn.Linear(3, 8)
                self.mlp.fc2 = nn.Linear(8, 3)
                self.mlp.act = nn.GELU()

            def forward(self, x):
                return x + self.mlp.fc2(
                    self.mlp.act(self.mlp.fc1(x))
                )

        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([Block(), Block()])

            def forward(self, images):
                x = images.flatten(2).transpose(1, 2)
                for block in self.blocks:
                    x = block(x)
                return x.transpose(1, 2).reshape(images.shape)

        self.model = nn.Module()
        self.model.backbone = Backbone()
        self.model.keypoint_head = nn.Conv2d(3, 2, 1)
        self.model.eval().requires_grad_(False)

        self.batches = [
            {"img": torch.randn(1, 3, 2, 2)}
            for _ in range(8)
        ]
        self.plan = [[0, 1, 4, 7], [1, 2, 5, 6]]

    def test_capture_and_restore(self):
        import torch
        from nuwa.model.vit import forward_heatmaps

        expected = []
        layer = self.model.backbone.blocks[0].mlp.fc2
        handle = layer.register_forward_pre_hook(
            lambda module, inputs:
                expected.append(
                    inputs[0].detach().numpy().copy()
                )
        )

        for batch in self.batches:
            forward_heatmaps(self.model, batch["img"])

        handle.remove()
        before = copy.deepcopy(self.model.state_dict())

        self.model.train()
        self.model.keypoint_head.eval()
        modes = [module.training for module in self.model.modules()]

        with tempfile.TemporaryDirectory() as td:
            filename = Path(td) / "h.npy"
            seq_capture(self.model, self.batches, 0, filename)

            np.testing.assert_allclose(
                np.load(filename),
                np.concatenate(expected, axis=0),
            )

        self.assertEqual(
            modes,
            [module.training for module in self.model.modules()],
        )
        self.assertFalse(layer._forward_pre_hooks)

        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_updated_prefix_and_fixed_selection(self):
        import torch
        from nuwa.method.pruning import prune_mlps
        from nuwa.model.vit import forward_heatmaps

        control = copy.deepcopy(self.model)
        original_second = copy.deepcopy(
            self.model.backbone.blocks[1].mlp
        )
        observed = []

        def observe(model, batches, index, filename):
            metadata = seq_capture(model, batches, index, filename)
            observed.append(np.load(filename).copy())
            return metadata

        with tempfile.TemporaryDirectory() as td:
            paths = []
            scores = []

            for index, kept in enumerate(self.plan):
                filename = Path(td) / f"global_{index}.npy"
                seq_capture(control, self.batches, index, filename)
                paths.append(filename)

                score = np.zeros(8, dtype=np.float32)
                score[kept] = 1
                scores.append(score)

            global_second = np.load(paths[1]).copy()
            prune_mlps(control, [4, 4], scores, paths, "optimize")

            reports = seq_steps(
                self.model,
                self.plan,
                self.batches,
                td,
                collect=observe,
            )

        self.assertEqual(
            [report["kept_indices"] for report in reports],
            self.plan,
        )
        self.assertFalse(np.allclose(observed[1], global_second))

        np.testing.assert_allclose(
            self.model.backbone.blocks[0].mlp.fc2.weight.numpy(),
            control.backbone.blocks[0].mlp.fc2.weight.numpy(),
            atol=1e-6,
        )
        seq_check_weights(control, self.model)

        expected = []
        for batch in self.batches:
            x = batch["img"].flatten(2).transpose(1, 2)
            x = self.model.backbone.blocks[0](x)
            expected.append(
                original_second.act(
                    original_second.fc1(x)
                ).numpy()
            )
            self.assertTrue(
                torch.isfinite(
                    forward_heatmaps(self.model, batch["img"])
                ).all()
            )

        np.testing.assert_allclose(
            observed[1],
            np.concatenate(expected, axis=0),
            atol=1e-6,
        )

        self.assertFalse(
            any(
                block.mlp.fc2._forward_pre_hooks
                for block in self.model.backbone.blocks
            )
        )

    def test_failure_cleanup_and_protected_weights(self):
        import torch

        bad = [{"img": torch.zeros(2, 3, 2, 2)}]

        with tempfile.TemporaryDirectory() as td:
            filename = Path(td) / "failed.npy"

            with self.assertRaises(ValueError):
                seq_capture(self.model, bad, 0, filename)

            self.assertFalse(filename.exists())

        self.assertFalse(
            self.model.backbone.blocks[0].mlp.fc2._forward_pre_hooks
        )

        changed = copy.deepcopy(self.model)
        with torch.no_grad():
            changed.backbone.blocks[0].mlp.fc1.weight[0, 0] += 1

        with self.assertRaises(RuntimeError):
            seq_check_weights(self.model, changed)

def seq_cpu_checks():
    import torch

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        SeqTorchChecks
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if (
        not result.wasSuccessful()
        or result.skipped
        or result.testsRun != 3
    ):
        raise RuntimeError("CPU 검사 실패. 본 실험을 시작하지 않습니다.")

    print("실제 Torch 수집·순차 보정 CPU 검사 통과", flush=True)

import inspect
import sys
import torch

from device_utils import resolve_device
from nuwa.model.checkpoint import (
    load_anchor_model, load_pose_checkpoint, verify_reload
)
from nuwa.model.utils import pose_config
from nuwa.model.vit import (
    attention_specs, forward_heatmaps, hidden_sizes
)
from nuwa.utils.io import atomic_torch_save, frozen_state_sha256
from nuwa.utils.utils import profile_pose_macs, seed_all


def run_four_way(base, output):
    base, output = path(base), path(output)

    previous = read_json(base / "experiment_settings.json")
    origin = path(previous["from_run"])
    source = seq_source_run(origin)
    s = source["settings"]

    if not torch.cuda.is_available():
        raise RuntimeError("GPU 연결 후 실행해줘.")

    device = resolve_device("cuda:0")
    torch.set_num_threads(s["threads"])
    seed_all(s["seed"])
    cfg = pose_config(s["config"])

    act_global = base / "activation_global/edge.pth"
    act_seq = base / "activation_sequential/edge.pth"
    old_taylor = origin / "taylor/edge.pth"

    # 재사용할 결과와 모델이 변경되지 않았는지 확인.
    for folder in (base, origin):
        result = read_json(folder / "experiment_result.json")
        if result.get("completed") is not True:
            raise ValueError("완료된 실험이 아닙니다: " + str(folder))

    for folder, pairs in (
        (
            base,
            [
                ("activation_global", act_global),
                ("activation_sequential", act_seq),
            ],
        ),
        (origin, [("taylor", old_taylor)]),
    ):
        comparison = read_json(folder / "comparison/comparison.json")

        if (
            comparison.get("status") != "complete"
            or comparison["protocol"]["split"] != "val"
        ):
            raise ValueError("완료된 validation 비교가 필요합니다.")

        rows = {row["label"]: row for row in comparison["models"]}

        for label, filename in pairs:
            if sha256(filename) != rows[label]["source_sha256"]:
                raise ValueError("저장 모델이 바뀌었습니다: " + label)

    ar = read_json(base / "activation_global/ofp_report.json")
    sr = read_json(base / "activation_sequential/ofp_report.json")
    tr = read_json(origin / "taylor/ofp_report.json")

    for report in (ar, sr, tr):
        for key in (
            "source_anchor_sha256",
            "target_pruning_rate",
            "anchor_hidden_sizes",
            "hidden_sizes",
            "attention",
        ):
            if report[key] != source["report"][key]:
                raise ValueError("공통 조건 불일치: " + key)

    if (
        ar["calibration"]["scoring_model_sha256"]
        != tr["calibration"]["scoring_model_sha256"]
    ):
        raise ValueError("점수 수집 당시의 MHA 모델이 다릅니다.")

    # Activation/Taylor의 원래 중요도 입력 조건이 같았는지 확인.
    seq_check_inputs(source["expected_crops"], tr["calibration"])

    act_plan = seq_plan(
        ar["anchor_hidden_sizes"], ar["hidden_sizes"], ar["mlp"]
    )
    if act_plan != source["plan"]:
        raise ValueError("Activation 선택 뉴런이 이전 기록과 다릅니다.")

    if seq_plan(
        sr["anchor_hidden_sizes"], sr["hidden_sizes"], sr["mlp"]
    ) != act_plan:
        raise ValueError("Activation 두 모델의 선택 뉴런이 다릅니다.")

    taylor_plan = seq_plan(
        tr["anchor_hidden_sizes"], tr["hidden_sizes"], tr["mlp"]
    )

    # 새로 전처리하지 않고 저장했던 실제 crop tensor를 사용.
    load_options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_options["weights_only"] = False

    fixed = torch.load(base / "fixed_crops.pt", **load_options)
    meta = read_json(base / "fixed_crops_metadata.json")

    seq_check_inputs(meta, fixed["metadata"])
    for report in (ar, sr):
        seq_check_inputs(meta, report["calibration"])

    # 메타데이터뿐 아니라 실제 tensor의 해시도 확인.
    for prefix in ("ranking", "calibration"):
        batches = fixed[prefix + "_batches"]
        indices = meta[prefix + "_dataset_indices"]

        if len(batches) != len(indices):
            raise ValueError("저장 crop 개수가 다릅니다.")

        digest = hashlib.sha256()

        for index, batch in zip(indices, batches):
            for name in ("img", "target", "target_weight"):
                value = batch[name].detach().cpu().contiguous()
                header = (
                    f"{index}:{name}:{tuple(value.shape)}:{value.dtype}"
                )
                digest.update(header.encode())
                digest.update(value.numpy().tobytes())

        if digest.hexdigest() != meta[prefix + "_input_sha256"]:
            raise ValueError("저장 crop tensor가 다릅니다: " + prefix)

    output = new_output(output)

    write_json(output / "input_reference.json", source["reference"])
    write_json(output / "experiment_settings.json", {
        "settings": s,
        "activation_source": portable(base),
        "selection_source": portable(origin),
        "method": "fixed_selection_ranking_by_compensation_2x2",
        "ranking_recomputed": False,
        "ranking_input_sha256": (
            source["expected_crops"]["ranking_input_sha256"]
        ),
        "calibration_input_sha256": meta["calibration_input_sha256"],
        "source_sha256": source_hashes(),
        "core_code_sha256": sha256(base / "notebook_code.txt"),
        "fixed_crops_file_sha256": sha256(base / "fixed_crops.pt"),
    })

    def operation():
        seq_cpu_checks()

        control, info = load_pose_checkpoint(cfg, act_global, device)
        reference, _ = load_anchor_model(
            cfg, path(s["anchor"]), device
        )

        # 완료된 Activation 모델의 MHA를 그대로 재사용.
        for destination, origin_block in zip(
            reference.backbone.blocks,
            control.backbone.blocks,
        ):
            destination.attn = copy.deepcopy(origin_block.attn)

        reference.eval().requires_grad_(False)

        model_hash = frozen_state_sha256(
            reference, list(reference.state_dict())
        )
        if model_hash != tr["calibration"]["scoring_model_sha256"]:
            raise ValueError("post-MHA 모델 해시가 다릅니다.")

        old, _ = load_pose_checkpoint(cfg, old_taylor, device)

        # Taylor 선택 기록이 실제 FC1과 일치하는지 확인.
        for index, kept in enumerate(taylor_plan):
            dense = reference.backbone.blocks[index].mlp
            selected = old.backbone.blocks[index].mlp
            indices = torch.tensor(
                kept, device=device, dtype=torch.long
            )

            if not torch.equal(
                dense.fc1.weight.index_select(0, indices),
                selected.fc1.weight,
            ):
                raise ValueError("Taylor FC1 선택 불일치")

            if dense.fc1.bias is not None:
                if not torch.equal(
                    dense.fc1.bias.index_select(0, indices),
                    selected.fc1.bias,
                ):
                    raise ValueError("Taylor FC1 bias 불일치")

        reference_state = reference.state_dict()

        for key, value in old.state_dict().items():
            if ".mlp.fc1." in key or key.endswith(".mlp.fc2.weight"):
                continue
            if not torch.equal(value, reference_state[key]):
                raise ValueError("MHA/기타 가중치 불일치: " + key)

        del old, control
        gc.collect()
        torch.cuda.empty_cache()

        probe = fixed["calibration_batches"][0]["img"].to(device)

        def build(mode):
            label = "taylor_" + mode
            directory = output / label
            directory.mkdir(parents=True, exist_ok=False)
            model = copy.deepcopy(reference)

            def progress(reports):
                write_json(directory / "progress.json", {
                    "completed_blocks": len(reports),
                    "mlp": reports,
                })

            with tempfile.TemporaryDirectory(
                prefix="nuwa_four_way_"
            ) as work:
                if mode == "sequential":
                    reports = seq_steps(
                        model,
                        taylor_plan,
                        fixed["calibration_batches"],
                        work,
                        on_step=progress,
                    )

                else:
                    reports = []

                    for index, kept in enumerate(taylor_plan):
                        print(
                            f"\nTaylor 기존 보정 MLP "
                            f"{index + 1}/{len(taylor_plan)}",
                            flush=True,
                        )
                        filename = Path(work) / f"block_{index}.npy"

                        try:
                            width = (
                                reference.backbone.blocks[index]
                                .mlp.fc1.out_features
                            )

                            if len(kept) < width:
                                # 기존 방식: 변경되지 않는 reference.
                                seq_capture(
                                    reference,
                                    fixed["calibration_batches"],
                                    index,
                                    filename,
                                )

                            reports.append(seq_replace(
                                model, index, kept, filename
                            ))

                        finally:
                            filename.unlink(missing_ok=True)

                        progress(reports)

            if seq_plan(
                tr["anchor_hidden_sizes"],
                ar["hidden_sizes"],
                reports,
            ) != taylor_plan:
                raise ValueError("Taylor 선택 뉴런이 바뀌었습니다.")

            profile, heatmaps = profile_pose_macs(
                model, probe, forward_heatmaps
            )

            for key in ("pose_macs", "parameters"):
                if profile[key] != ar["final_profile"][key]:
                    raise ValueError("동일 압축 예산 불일치: " + key)

            if not torch.isfinite(heatmaps).all().item():
                raise ValueError("heatmap에 NaN/Inf가 있습니다.")

            if mode == "sequential":
                global_model, _ = load_pose_checkpoint(
                    cfg, output / "taylor_global/edge.pth", device
                )
                differences = seq_check_weights(global_model, model)
                del global_model
            else:
                differences = None

            report = copy.deepcopy(tr)
            report.update({
                "importance": "taylor",
                "compensation": mode,
                "ranking_recomputed": False,
                "mlp": reports,
                "ranking_metadata": tr["calibration"],
                "calibration": dict(
                    meta,
                    importance="taylor",
                    scoring_model_sha256=model_hash,
                ),
                "calibration_ranking_hash_is_selection_source": False,
                "selection_source": portable(origin / "taylor"),
                "final_profile": profile,
                "device": str(device),
                "edge_val_ap": None,
                "source_smoke_test": False,
                "fc2_difference_from_global": differences,
            })
            report.pop("checkpoint_reload_max_abs_error", None)
            report.pop("standalone_checkpoint_reload", None)

            payload = dict(
                report,
                format_version=1,
                architecture={
                    "original_hidden_sizes": (
                        info["architecture"]["original_hidden_sizes"]
                    ),
                    "hidden_sizes": hidden_sizes(model),
                    "attention": attention_specs(model),
                },
                state_dict={
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
            )

            checkpoint = directory / "edge.pth"
            atomic_torch_save(payload, checkpoint)

            check = verify_reload(model, cfg, checkpoint, probe)
            report["standalone_checkpoint_reload"] = check["passed"]
            report["checkpoint_reload_max_abs_error"] = (
                check["max_abs_error"]
            )
            write_json(directory / "ofp_report.json", report)

            del model, payload, heatmaps
            gc.collect()
            torch.cuda.empty_cache()

            return checkpoint

        print("\n=== Taylor 기존 보정 ===", flush=True)
        taylor_global = build("global")

        print("\n=== Taylor 순차 보정 ===", flush=True)
        taylor_seq = build("sequential")

        del reference, probe, info
        gc.collect()
        torch.cuda.empty_cache()

        models = {
            "activation_global": act_global,
            "activation_sequential": act_seq,
            "taylor_global": taylor_global,
            "taylor_sequential": taylor_seq,
        }

        # 네 압축 모델과 baseline/anchor를 같은 실행에서 평가.
        command = seq_comparison_command(
            source, output, str(device)
        )
        start = command.index("--edge") + 1
        end = command.index("--out-dir")
        command[start:end] = [
            label + "=" + str(filename)
            for label, filename in models.items()
        ]
        call_main(command)

        summary = read_json(output / "comparison/comparison.json")
        if summary.get("status") != "complete":
            raise RuntimeError("비교가 완료되지 않았습니다.")

        ap = {
            row["model"]: row["AP"]
            for row in summary["summary"]
        }
        effects = {
            "Activation 순차 보정 효과": (
                ap["activation_sequential"] - ap["activation_global"]
            ),
            "Taylor 순차 보정 효과": (
                ap["taylor_sequential"] - ap["taylor_global"]
            ),
            "기존 보정에서 Taylor 효과": (
                ap["taylor_global"] - ap["activation_global"]
            ),
            "순차 보정에서 Taylor 효과": (
                ap["taylor_sequential"] - ap["activation_sequential"]
            ),
            "Taylor+순차 결합 개선": (
                ap["taylor_sequential"] - ap["activation_global"]
            ),
            "Taylor+순차의 baseline 대비": (
                ap["taylor_sequential"] - ap["baseline"]
            ),
        }

        write_json(output / "matched_conditions.json", {
            "passed": True,
            "same_anchor": True,
            "same_mha": True,
            "same_mlp_widths": True,
            "same_saved_calibration_tensors": True,
            "same_original_ranking_inputs": True,
            "same_selection_within_each_compensation_pair": True,
            "checkpoint_sha256": {
                label: sha256(filename)
                for label, filename in models.items()
            },
        })
        write_json(output / "experiment_result.json", {
            "completed": True,
            "smoke_test": False,
            "effects_AP_points": effects,
        })

        print("\n=== 효과 비교: AP 포인트 ===", flush=True)
        for name, value in effects.items():
            print(f"{name}: {value:+.2f}", flush=True)

        print(
            "\n결과:", output / "comparison/comparison.md",
            flush=True,
        )

    return run_guarded(output, operation)

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", required=True, help='완료된 Activation global/sequential 비교 폴더')
    parser.add_argument("--out-dir", required=True, help='새 출력 폴더')
    args = parser.parse_args(argv)
    output = path(args.out_dir)
    existed = output.exists()
    snapshot = (Path(__file__).resolve().parents[2] /
                "docs/nuwa_experiments/results/horse/notebook_code.txt")
    saved_code = snapshot.read_text(encoding="utf-8")
    try:
        return run_four_way(args.base_run, args.out_dir)
    finally:
        if not existed and output.is_dir():
            (output / "notebook_code.txt").write_text(saved_code, encoding="utf-8")


if __name__ == "__main__":
    main()
