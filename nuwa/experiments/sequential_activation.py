"""Drive에 저장된 horse_activation 실행 코드. 마지막 호출만 명시적 CLI로 변경."""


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

def seq_build(source, fixed, output, device):
    import torch

    from device_utils import resolve_device
    from nuwa.model.checkpoint import (
        load_anchor_model, load_pose_checkpoint, verify_reload,
    )
    from nuwa.model.utils import pose_config
    from nuwa.model.vit import (
        attention_specs, forward_heatmaps, hidden_sizes,
    )
    from nuwa.utils.io import atomic_torch_save, frozen_state_sha256
    from nuwa.utils.utils import profile_pose_macs, seed_all

    s = source["settings"]
    original = source["report"]

    device = resolve_device(device)
    torch.set_num_threads(s["threads"])
    seed_all(s["seed"])
    cfg = pose_config(s["config"])

    control, control_info = load_pose_checkpoint(
        cfg, source["control"], device
    )
    model, _ = load_anchor_model(
        cfg, path(s["anchor"]), device
    )

    if (
        hidden_sizes(model) != original["anchor_hidden_sizes"]
        or hidden_sizes(control) != original["hidden_sizes"]
    ):
        raise ValueError("기존 report와 실제 모델 폭이 다릅니다.")

    # MHA는 재계산하지 않고 기존 Activation 모델의 값을 복사
    for destination, origin in zip(
        model.backbone.blocks, control.backbone.blocks
    ):
        destination.attn = copy.deepcopy(origin.attn)

    model.eval().requires_grad_(False)
    control.eval().requires_grad_(False)

    start_hash = frozen_state_sha256(
        model, list(model.state_dict())
    )
    if start_hash != original["calibration"]["scoring_model_sha256"]:
        raise ValueError("기존 post-MHA 모델과 상태가 다릅니다.")

    # report에 기록된 뉴런과 실제 FC1 가중치도 일치하는지 확인
    for index, kept in enumerate(source["plan"]):
        indices = torch.tensor(
            kept, device=device, dtype=torch.long
        )
        dense = model.backbone.blocks[index].mlp
        selected = control.backbone.blocks[index].mlp

        if not torch.equal(
            dense.fc1.weight.index_select(0, indices),
            selected.fc1.weight,
        ):
            raise ValueError("기존 FC1 선택이 report와 다릅니다.")

        if (
            dense.fc1.bias is not None
            and not torch.equal(
                dense.fc1.bias.index_select(0, indices),
                selected.fc1.bias,
            )
        ):
            raise ValueError("기존 FC1 bias 선택이 다릅니다.")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def progress(reports):
        write_json(
            output / "sequential_progress.json",
            {
                "completed_blocks": len(reports),
                "total_blocks": len(source["plan"]),
                "mlp": reports,
            },
        )

    with tempfile.TemporaryDirectory(prefix="nuwa_sequential_") as work_dir:
        reports = seq_steps(
            model,
            source["plan"],
            fixed["calibration_batches"],
            work_dir,
            on_step=progress,
        )

    differences = seq_check_weights(control, model)

    probe = fixed["calibration_batches"][0]["img"].to(device)
    final_profile, heatmaps = profile_pose_macs(
        model, probe, forward_heatmaps
    )
    control_profile, _ = profile_pose_macs(
        control, probe, forward_heatmaps
    )

    for key in ("pose_macs", "parameters"):
        if (
            final_profile[key] != control_profile[key]
            or final_profile[key] != original["final_profile"][key]
        ):
            raise RuntimeError("동일 구조 예산이 유지되지 않았습니다: " + key)

    if not torch.isfinite(heatmaps).all().item():
        raise RuntimeError("유효하지 않은 heatmap입니다.")

    report = copy.deepcopy(original)
    report.update({
        "importance": "activation",
        "compensation": "sequential_current_prefix",
        "reconstruction_target": SEQ_TARGET,
        "mlp": reports,
        "calibration": fixed["metadata"],
        "source_control": portable(source["control"]),
        "source_control_sha256": sha256(source["control"]),
        "scoring_model_sha256": start_hash,
        "final_profile": final_profile,
        "same_kept_indices": True,
        "same_mha_weights": True,
        "only_fc2_weights_may_differ": True,
        "fc2_max_abs_difference_from_global": differences,
        "first_block_fc2_max_abs_difference_from_global":
            differences.get("backbone.blocks.0.mlp.fc2.weight"),
        "optimizer_steps": 0,
        "ranking_recomputed": False,
        "elapsed_sequential_seconds": time.perf_counter() - started,
        "device": str(device),
        "edge_val_ap": None,
    })
    report.pop("checkpoint_reload_max_abs_error", None)
    report.pop("standalone_checkpoint_reload", None)

    payload = dict(
        report,
        format_version=1,
        architecture={
            "original_hidden_sizes":
                control_info["architecture"]["original_hidden_sizes"],
            "hidden_sizes": hidden_sizes(model),
            "attention": attention_specs(model),
        },
        state_dict={
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
    )

    checkpoint = output / "edge.pth"
    atomic_torch_save(payload, checkpoint)

    verification = verify_reload(model, cfg, checkpoint, probe)
    report["checkpoint_reload_max_abs_error"] = verification["max_abs_error"]
    report["standalone_checkpoint_reload"] = verification["passed"]

    write_json(output / "ofp_report.json", report)

    print(
        "\n동일 뉴런·동일 MHA·동일 MACs·FC2 외 가중치 동일·재로딩 검사 통과",
        flush=True,
    )

    del model, control, payload, control_info
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return report

def seq_execute(from_run, output, device=None):
    import random
    import numpy as np
    import torch

    from device_utils import resolve_device
    from nuwa.model.checkpoint import (
        load_anchor_model,
        load_pose_checkpoint,
        verify_reload,
    )
    from nuwa.model.utils import pose_config
    from nuwa.model.vit import (
        attention_specs,
        forward_heatmaps,
        hidden_sizes,
    )
    from nuwa.utils.io import atomic_torch_save, frozen_state_sha256
    from nuwa.utils.utils import profile_pose_macs, seed_all

    source = seq_source_run(from_run)
    device = device or source["settings"]["device"]
    output = new_output(output)

    write_json(output / "input_reference.json", source["reference"])
    write_json(
        output / "fixed_neuron_plan.json",
        {"kept_indices": source["plan"]},
    )
    write_json(output / "source_ofp_report.json", source["report"])
    write_json(output / "experiment_settings.json", {
        "schema_version": 1,
        "settings": dict(source["settings"], device=device),
        "method": "fixed_selection_global_vs_sequential_new_crops",
        "target": SEQ_TARGET,
        "from_run": portable(source["directory"]),
        "previous_control_sha256": sha256(source["control"]),
        "source_sha256": source_hashes(),
        "previous_AP_is_not_the_new_control": True,
    })

    def collect_stable_crops():
        # 데이터셋 생성 과정의 난수까지 고정합니다.
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()

        try:
            seed = int(source["settings"]["seed"])
            random.seed(seed)
            np.random.seed(seed)
            generator = torch.Generator(device="cpu").manual_seed(seed)
            torch.set_rng_state(generator.get_state())
            return collect_fixed_train_crops(source["settings"])
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)

    def rebuild_global(fixed):
        settings = source["settings"]
        original = source["report"]
        target_device = resolve_device(device)

        torch.set_num_threads(settings["threads"])
        seed_all(settings["seed"])
        cfg = pose_config(settings["config"])

        old, old_info = load_pose_checkpoint(
            cfg, source["control"], target_device
        )
        reference, _ = load_anchor_model(
            cfg, path(settings["anchor"]), target_device
        )

        # 기존 실험과 같은 MHA 가중치를 사용합니다.
        for destination, origin in zip(
            reference.backbone.blocks,
            old.backbone.blocks,
        ):
            destination.attn = copy.deepcopy(origin.attn)

        reference.eval().requires_grad_(False)
        old.eval().requires_grad_(False)

        model_hash = frozen_state_sha256(
            reference, list(reference.state_dict())
        )
        if model_hash != original["calibration"]["scoring_model_sha256"]:
            raise ValueError("기존 post-MHA 모델과 일치하지 않습니다.")

        global_model = copy.deepcopy(reference)
        directory = output / "activation_global"
        directory.mkdir(parents=True, exist_ok=False)
        reports = []

        with tempfile.TemporaryDirectory(
            prefix="nuwa_global_features_"
        ) as work:
            for index, kept in enumerate(source["plan"]):
                print(
                    f"\n기존 보정 MLP {index + 1}/{len(source['plan'])}",
                    flush=True,
                )

                feature_path = Path(work) / f"global_{index:02d}.npy"
                width = reference.backbone.blocks[index].mlp.fc1.out_features

                if len(kept) == width:
                    report = {
                        "block": index,
                        "hidden_before": width,
                        "hidden_after": width,
                        "kept_indices": list(kept),
                        "compensated": False,
                    }
                else:
                    try:
                        # 기존 방식: 모든 특징을 변경되지 않는
                        # post-MHA reference에서 수집합니다.
                        metadata = seq_capture(
                            reference,
                            fixed["calibration_batches"],
                            index,
                            feature_path,
                        )
                        report = seq_replace(
                            global_model,
                            index,
                            kept,
                            feature_path,
                        )
                        report["global_features"] = metadata
                    finally:
                        feature_path.unlink(missing_ok=True)

                reports.append(report)

        # 구조와 FC2 외 가중치는 기존 Activation과 같아야 합니다.
        seq_check_weights(old, global_model)

        probe = fixed["calibration_batches"][0]["img"].to(target_device)
        profile, heatmaps = profile_pose_macs(
            global_model, probe, forward_heatmaps
        )

        for key in ("pose_macs", "parameters"):
            if profile[key] != original["final_profile"][key]:
                raise RuntimeError("압축 구조가 바뀌었습니다: " + key)

        if not torch.isfinite(heatmaps).all().item():
            raise RuntimeError("대조군 heatmap이 유효하지 않습니다.")

        report = copy.deepcopy(original)
        report.update({
            "compensation": "global_new_frozen_crops",
            "calibration": dict(
                fixed["metadata"],
                importance="activation",
                scoring_model_sha256=model_hash,
            ),
            "mlp": reports,
            "final_profile": profile,
            "ranking_recomputed": False,
            "selection_source": portable(source["directory"]),
            "device": str(target_device),
            "edge_val_ap": None,
        })
        report.pop("checkpoint_reload_max_abs_error", None)
        report.pop("standalone_checkpoint_reload", None)

        checkpoint = directory / "edge.pth"
        payload = dict(
            report,
            format_version=1,
            architecture={
                "original_hidden_sizes": (
                    old_info["architecture"]["original_hidden_sizes"]
                ),
                "hidden_sizes": hidden_sizes(global_model),
                "attention": attention_specs(global_model),
            },
            state_dict={
                key: value.detach().cpu().clone()
                for key, value in global_model.state_dict().items()
            },
        )
        atomic_torch_save(payload, checkpoint)

        verification = verify_reload(
            global_model, cfg, checkpoint, probe
        )
        report["checkpoint_reload_max_abs_error"] = (
            verification["max_abs_error"]
        )
        report["standalone_checkpoint_reload"] = verification["passed"]
        write_json(directory / "ofp_report.json", report)

        del old, old_info, reference, global_model, payload, probe, heatmaps
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return checkpoint, report

    def operation():
        seq_cpu_checks()

        print("\n=== 공통 crop 수집 ===", flush=True)
        fixed = collect_stable_crops()

        print("\n=== 같은 crop이 재생성되는지 확인 ===", flush=True)
        repeated = collect_stable_crops()
        seq_check_inputs(fixed["metadata"], repeated["metadata"])
        del repeated
        gc.collect()
        print("crop 재현성 검사 통과", flush=True)

        old_metadata = source["expected_crops"]
        hash_keys = (
            "ranking_input_sha256",
            "calibration_input_sha256",
        )

        # 기존과 데이터·종·분할·샘플 인덱스 등은 유지합니다.
        for key in INPUT_KEYS:
            if key not in hash_keys:
                if old_metadata.get(key) != fixed["metadata"].get(key):
                    raise ValueError(
                        "이전 실험과 데이터 조건이 다릅니다: " + key
                    )

        write_json(
            output / "fixed_crops_metadata.json",
            fixed["metadata"],
        )
        write_json(output / "crop_protocol.json", {
            "seed_before_dataset_construction": True,
            "repeat_collection_hashes_match": True,
            "both_controls_rebuilt_on_new_crops": True,
            "old_input_hashes": {
                key: old_metadata[key] for key in hash_keys
            },
            "new_input_hashes": {
                key: fixed["metadata"][key] for key in hash_keys
            },
        })

        # 다음 실험에서 그대로 재사용할 실제 입력도 저장합니다.
        atomic_torch_save(fixed, output / "fixed_crops.pt")

        print("\n=== 기존 보정 대조군 생성 ===", flush=True)
        checkpoint, global_report = rebuild_global(fixed)
        fresh_source = dict(
            source,
            control=checkpoint,
            report=global_report,
        )

        print("\n=== 순차 보정 모델 생성 ===", flush=True)
        report = seq_build(
            fresh_source,
            fixed,
            output / "activation_sequential",
            device,
        )

        write_json(output / "matched_conditions.json", {
            "passed": True,
            "same_kept_indices": report["same_kept_indices"],
            "same_mha_weights": report["same_mha_weights"],
            "same_new_input_crops": True,
            "same_macs_and_parameters": True,
            "only_fc2_weights_may_differ": (
                report["only_fc2_weights_may_differ"]
            ),
            "new_global_control_rebuilt": True,
            "target_function": SEQ_TARGET,
        })

        del fixed
        gc.collect()

        print("\n=== Validation 비교 ===", flush=True)
        call_main(seq_comparison_command(fresh_source, output, device))

        summary = read_json(output / "comparison/comparison.json")
        if summary.get("status") != "complete":
            raise RuntimeError("비교가 완료되지 않았습니다.")

        rows = {
            row["model"]: row["AP"]
            for row in summary["summary"]
        }
        delta = rows["activation_sequential"] - rows["activation_global"]

        result = {
            "schema_version": 1,
            "completed": True,
            "smoke_test": False,
            "delta_AP_points": delta,
            "comparison": portable(output / "comparison/comparison.md"),
        }
        write_json(output / "experiment_result.json", result)

        print(f"\n순차 보정 AP 차이: {delta:+.4f}", flush=True)
        return result

    return run_guarded(output, operation)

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

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", required=True, help='완료된 Activation/Taylor global 비교 폴더')
    parser.add_argument("--out-dir", required=True, help='새 출력 폴더')
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    output = path(args.out_dir)
    existed = output.exists()
    snapshot = (Path(__file__).resolve().parents[2] /
                "docs/nuwa_experiments/results/horse_activation/notebook_code.txt")
    saved_code = snapshot.read_text(encoding="utf-8")
    try:
        return seq_execute(args.from_run, args.out_dir, device=args.device)
    finally:
        if not existed and output.is_dir():
            (output / "notebook_code.txt").write_text(saved_code, encoding="utf-8")


if __name__ == "__main__":
    main()
