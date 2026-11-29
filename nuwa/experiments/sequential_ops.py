"""Sequential operations extracted unchanged from the saved Colab code."""
from pathlib import Path
from numbers import Integral
import hashlib
import numpy as np
SEQ_TARGET = "original_local_fc2_on_current_prefix_post_gelu_features"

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
