"""Pose Loss Taylor 점수. 노트북에서 수치미분·T4 실행을 확인한 계산 경로."""

def collect_pose_taylor_scores(model, batches, expected_count=None):
    """
    점수:
        score[j] = mean_crop(abs(d pose_loss / d gate[j]))

    batches:
        전처리된 train crop을 하나씩 반환하는 iterable.
        각 항목에 img, target, target_weight가 필요함.

    반환:
        블록별 뉴런 점수 목록 — NumPy 배열
        수집 정보 — dict
    """
    # 함수 호출 시에만 PyTorch 등을 불러옴
    import time
    import numpy as np
    import torch

    from nuwa.model.vit import (
        forward_heatmaps,
        heatmap_task_loss,
        hidden_sizes,
    )

    if expected_count is not None and expected_count <= 0:
        raise ValueError("expected_count는 양수여야 해.")

    widths = hidden_sizes(model)
    parameters = list(model.parameters())
    device = parameters[0].device

    # 종료 후 원래 상태로 복원하기 위한 기록
    original_grad_flags = [p.requires_grad for p in parameters]
    original_modes = [(module, module.training)
                      for module in model.modules()]

    handles = []
    gates = []
    visits = [0] * len(widths)
    score_sums = [np.zeros(width, dtype=np.float64)
                  for width in widths]

    count = 0
    loss_sum = 0.0
    started = time.perf_counter()

    try:
        model.eval()

        # 원본 가중치는 고정
        for parameter in parameters:
            parameter.requires_grad_(False)

        # 바깥에서 no_grad를 사용하더라도 게이트 미분은 활성화
        with torch.enable_grad():

            # 각 블록의 GELU 출력에 채널별 게이트 연결
            for block_id, block in enumerate(model.backbone.blocks):
                gate = torch.ones(
                    widths[block_id],
                    device=device,
                    dtype=block.mlp.fc2.weight.dtype,
                    requires_grad=True,
                )
                gates.append(gate)

                def apply_gate(module, inputs, output, index=block_id):
                    if (
                        output.ndim != 3
                        or output.shape[0] != 1
                        or output.shape[-1] != widths[index]
                    ):
                        raise ValueError(
                            "활성값은 [1, 토큰 수, 중간 뉴런 수]여야 해."
                        )

                    visits[index] += 1

                    # 하나의 채널 게이트를 모든 토큰에 공통 적용
                    return output * gates[index].view(1, 1, -1)

                handles.append(
                    block.mlp.act.register_forward_hook(apply_gate)
                )

            for batch in batches:
                # DataContainer 해제·전처리가 완료된 tensor를 받음
                data = {
                    name: batch[name].to(device)
                    for name in ("img", "target", "target_weight")
                }

                if data["img"].shape[0] != 1:
                    raise ValueError("Taylor 점수 계산은 batch size 1로 해줘.")

                previous_visits = list(visits)

                heatmaps = forward_heatmaps(model, data["img"])
                loss = heatmap_task_loss(
                    model,
                    heatmaps,
                    data["target"],
                    data["target_weight"],
                )

                if (
                    not torch.isfinite(heatmaps).all().item()
                    or not torch.isfinite(loss).item()
                ):
                    raise RuntimeError("예측 또는 loss에 NaN/Inf가 있어.")

                # optimizer나 backward 누적 없이 게이트 gradient만 계산
                gradients = torch.autograd.grad(
                    loss,
                    gates,
                    create_graph=False,
                    retain_graph=False,
                )

                if any(
                    current != previous + 1
                    for current, previous in zip(visits, previous_visits)
                ):
                    raise RuntimeError(
                        "각 게이트가 crop마다 정확히 한 번 사용돼야 해."
                    )

                for block_id, gradient in enumerate(gradients):
                    if not torch.isfinite(gradient).all().item():
                        raise RuntimeError("게이트 gradient에 NaN/Inf가 있어.")

                    # 중요: crop별 절댓값을 먼저 취하고 나중에 평균
                    score_sums[block_id] += (
                        gradient.detach().abs().double().cpu().numpy()
                    )

                count += 1
                loss_sum += loss.detach().item()

                if (
                    count == 1
                    or count % 10 == 0
                    or count == expected_count
                ):
                    print(
                        f"Taylor 점수 계산: {count}/{expected_count or '?'}",
                        flush=True,
                    )

                del heatmaps, loss, gradients

        if count == 0:
            raise ValueError("점수를 계산할 crop이 없어.")

        if expected_count is not None and count != expected_count:
            raise ValueError(
                f"예상 crop 수 {expected_count}개와 실제 {count}개가 달라."
            )

        scores = [
            (total / count).astype(np.float32)
            for total in score_sums
        ]

        if any(not np.isfinite(score).all() for score in scores):
            raise RuntimeError("최종 Taylor 점수에 NaN/Inf가 있어.")

        if not any(np.any(score > 0) for score in scores):
            raise RuntimeError(
                "모든 Taylor 점수가 0이야. 정답과 target_weight를 확인해줘."
            )

        metadata = {
            "importance": "taylor",
            "ranking": "mean_crop(abs(d_pose_loss/d_channel_gate))",
            "ranking_crops": count,
            "batch_size": 1,
            "mean_pose_loss": loss_sum / count,
            "gate_updates": 0,
            "elapsed_seconds": time.perf_counter() - started,
        }

        return scores, metadata

    finally:
        # 성공하거나 오류가 나더라도 임시 게이트 제거
        for handle in handles:
            handle.remove()

        # 기존 gradient 허용 여부와 train/eval 상태 복원
        for parameter, flag in zip(parameters, original_grad_flags):
            parameter.requires_grad_(flag)

        for module, training in original_modes:
            module.training = training
