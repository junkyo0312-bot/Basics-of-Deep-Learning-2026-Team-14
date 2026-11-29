"""동일한 train crop과 FC2 보정 특징을 공유하는 데이터 수집."""

from .. import paths as _paths  # 묶음 MMPose 경로를 먼저 등록

def collect_fixed_train_crops(settings):
    """
    같은 전처리 입력을 Activation/Taylor와 FC2 보정에 재사용.

    반환:
        ranking_batches: 중요도 계산용 CPU tensor 목록
        calibration_batches: FC2 보정용 CPU tensor 목록
        metadata: 선택 인덱스와 실제 입력 해시

    데이터는 train subset만 사용하며 batch size는 1.
    """
    import copy
    import hashlib
    import random

    import numpy as np
    import torch

    from mmpose.datasets import build_dataset, build_dataloader
    from nuwa.dataset.utils import evaluation_paths, move_batch
    from nuwa.model.utils import pose_config
    from nuwa.paths import resolve_data_root
    from nuwa.species import normalize_species
    from nuwa.utils.console import library_output
    from nuwa.utils.io import file_sha256

    seed = int(settings["seed"])
    species = normalize_species(settings["species"])
    split_id = int(settings["split_id"])

    ranking_limit = settings["importance_samples"]
    calibration_limit = settings["calibration_samples"]

    for name, value in (
        ("importance_samples", ranking_limit),
        ("calibration_samples", calibration_limit),
    ):
        if value is None and name == "importance_samples":
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name}은 양수여야 해.")

    # 호출 전의 난수 상태를 보관
    previous_python_rng = random.getstate()
    previous_numpy_rng = np.random.get_state()
    previous_torch_rng = torch.get_rng_state()

    try:
        # 기존 config를 직접 수정하지 않도록 복사
        cfg = copy.deepcopy(pose_config(settings["config"]))
        data_root = resolve_data_root(settings["data_root"])

        annotation_path, image_root, _ = evaluation_paths(
            data_root, species, "train", split_id
        )

        cfg.data.train.ann_file = str(annotation_path)
        cfg.data.train.img_prefix = str(image_root) + "/"
        cfg.data.train.test_mode = False

        with library_output():
            dataset = build_dataset(cfg.data.train)

        total = len(dataset)
        if total == 0:
            raise ValueError("사용 가능한 train crop이 없어.")

        ranking_count = (
            total if ranking_limit is None
            else min(ranking_limit, total)
        )
        calibration_count = min(calibration_limit, total)

        # 중요도/보정 샘플을 각각 seed로 고정
        ranking_indices = sorted(
            random.Random(seed).sample(range(total), ranking_count)
        )
        calibration_indices = sorted(
            random.Random(seed).sample(range(total), calibration_count)
        )

        ranking_set = set(ranking_indices)
        calibration_set = set(calibration_indices)
        required_indices = ranking_set | calibration_set

        loader = build_dataloader(
            dataset,
            samples_per_gpu=1,
            workers_per_gpu=0,
            dist=False,
            shuffle=False,
            drop_last=False,
            pin_memory=False,
        )

        # 전처리의 난수도 고정. CUDA RNG는 건드리지 않음.
        random.seed(seed)
        np.random.seed(seed)
        cpu_generator = torch.Generator(device="cpu").manual_seed(seed)
        torch.set_rng_state(cpu_generator.get_state())

        cached = {}
        ranking_hash = hashlib.sha256()
        calibration_hash = hashlib.sha256()
        names = ("img", "target", "target_weight")

        # 전체 train 순서대로 전처리하되 필요한 crop만 보관
        for index, batch in enumerate(loader):
            if index >= total:
                raise RuntimeError("예상보다 많은 train batch가 생성됐어.")

            if index in required_indices:
                data = move_batch(batch, torch.device("cpu"))
                crop = {}

                for name in names:
                    value = data[name]

                    if not torch.is_tensor(value):
                        raise TypeError(f"{name}이 tensor가 아니야.")

                    crop[name] = (
                        value.detach().cpu().contiguous().clone()
                    )

                if crop["img"].shape[0] != 1:
                    raise ValueError("공통 crop은 batch size 1이어야 해.")

                cached[index] = crop

                # 인덱스뿐 아니라 실제 전처리 입력/정답도 기록
                for name in names:
                    value = crop[name]
                    header = (
                        f"{index}:{name}:{tuple(value.shape)}:{value.dtype}"
                    ).encode()
                    raw = value.numpy().tobytes()

                    if index in ranking_set:
                        ranking_hash.update(header)
                        ranking_hash.update(raw)

                    if index in calibration_set:
                        calibration_hash.update(header)
                        calibration_hash.update(raw)

            if index == 0 or (index + 1) % 50 == 0 or index + 1 == total:
                print(
                    f"공통 train crop 준비: {index + 1}/{total}",
                    flush=True,
                )

        if set(cached) != required_indices:
            raise RuntimeError("필요한 train crop을 모두 수집하지 못했어.")

        metadata = {
            "species": species,
            "split_id": split_id,
            "source_split": "train",
            "annotation_file": str(annotation_path),
            "annotation_sha256": file_sha256(annotation_path),
            "train_animals": total,
            "ranking_crops": ranking_count,
            "calibration_crops": calibration_count,
            "ranking_dataset_indices": ranking_indices,
            "calibration_dataset_indices": calibration_indices,
            "ranking_input_sha256": ranking_hash.hexdigest(),
            "calibration_input_sha256": calibration_hash.hexdigest(),
            "seed": seed,
            "batch_size": 1,
        }

        return {
            "ranking_batches": [
                cached[index] for index in ranking_indices
            ],
            "calibration_batches": [
                cached[index] for index in calibration_indices
            ],
            "metadata": metadata,
        }

    finally:
        # 이 함수가 이후 실험의 난수 상태에 영향을 주지 않도록 복원
        random.setstate(previous_python_rng)
        np.random.set_state(previous_numpy_rng)
        torch.set_rng_state(previous_torch_rng)


def collect_activation_and_calibration(model, fixed_crops, feature_dir):
    """
    기존 Activation 점수:
        sum_crop(abs(sum_tokens(post_GELU_activation)))

    FC2 보정 특징:
        calibration crop의 post-GELU 활성값을 블록별 .npy에 저장.

    입력 model:
        동일한 anchor에 기존 MHA 압축까지 적용한 모델.

    반환:
        activation_scores: 블록별 점수 배열
        feature_paths: 기존 prune_mlps()에 전달할 .npy 경로
        metadata: 수집 정보
    """
    import time
    from pathlib import Path

    import numpy as np
    import torch

    from nuwa.model.vit import forward_heatmaps, hidden_sizes

    metadata = dict(fixed_crops["metadata"])

    if metadata.get("source_split") != "train":
        raise ValueError("특징 수집에는 train crop만 사용해야 해.")

    ranking_indices = metadata["ranking_dataset_indices"]
    calibration_indices = metadata["calibration_dataset_indices"]

    ranking_batches = fixed_crops["ranking_batches"]
    calibration_batches = fixed_crops["calibration_batches"]

    if (
        len(ranking_indices) != len(ranking_batches)
        or len(calibration_indices) != len(calibration_batches)
        or not ranking_batches
        or not calibration_batches
    ):
        raise ValueError("crop 목록과 인덱스를 확인해줘.")

    if (
        len(set(ranking_indices)) != len(ranking_indices)
        or len(set(calibration_indices)) != len(calibration_indices)
    ):
        raise ValueError("crop 인덱스에 중복이 있어.")

    # 겹치는 crop은 한 번만 forward
    batches_by_index = dict(zip(ranking_indices, ranking_batches))

    for index, batch in zip(calibration_indices, calibration_batches):
        if index in batches_by_index:
            for name in ("img", "target", "target_weight"):
                if not torch.equal(
                    batches_by_index[index][name], batch[name]
                ):
                    raise ValueError(
                        "같은 인덱스인데 실제 crop 또는 정답이 달라."
                    )
        else:
            batches_by_index[index] = batch

    ranking_set = set(ranking_indices)
    calibration_slots = {
        index: slot for slot, index in enumerate(calibration_indices)
    }

    directory = Path(feature_dir)
    directory.mkdir(parents=True, exist_ok=True)

    if any(directory.iterdir()):
        raise FileExistsError(
            f"보정 특징은 비어 있는 새 폴더에 저장해야 해: {directory}"
        )

    widths = hidden_sizes(model)
    device = next(model.parameters()).device

    scores = [
        np.zeros(width, dtype=np.float32)
        for width in widths
    ]

    arrays = [None] * len(widths)
    feature_paths = [
        directory / f"block_{index:02d}.npy"
        for index in range(len(widths))
    ]

    token_counts = [None] * len(widths)
    visits = [0] * len(widths)
    handles = []
    context = {"dataset_index": None}

    original_modes = [
        (module, module.training) for module in model.modules()
    ]

    completed = False
    started = time.perf_counter()

    try:
        model.eval()

        for block_id, block in enumerate(model.backbone.blocks):

            def capture_activation(module, inputs, output, index=block_id):
                if (
                    output.ndim != 3
                    or output.shape[0] != 1
                    or output.shape[-1] != widths[index]
                ):
                    raise ValueError(
                        "활성값은 [1, 토큰 수, 중간 뉴런 수]여야 해."
                    )

                if not torch.isfinite(output).all().item():
                    raise RuntimeError("활성값에 NaN/Inf가 있어.")

                tokens = int(output.shape[1])

                if token_counts[index] is None:
                    token_counts[index] = tokens
                elif token_counts[index] != tokens:
                    raise ValueError("crop마다 토큰 수가 달라.")

                dataset_index = context["dataset_index"]

                # 기존 NuWa 점수: 토큰 합 → 절댓값 → crop 간 합
                if dataset_index in ranking_set:
                    scores[index] += (
                        output.sum(dim=(0, 1))
                        .abs()
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                    )

                # 보정용 crop이면 post-GELU 활성값 저장
                slot = calibration_slots.get(dataset_index)

                if slot is not None:
                    if arrays[index] is None:
                        arrays[index] = np.lib.format.open_memmap(
                            feature_paths[index],
                            mode="w+",
                            dtype=np.float32,
                            shape=(
                                len(calibration_indices),
                                tokens,
                                widths[index],
                            ),
                        )

                    arrays[index][slot] = (
                        output[0].detach().float().cpu().numpy()
                    )

                visits[index] += 1

            handles.append(
                block.mlp.act.register_forward_hook(capture_activation)
            )

        total = len(batches_by_index)

        with torch.no_grad():
            for number, dataset_index in enumerate(
                sorted(batches_by_index), start=1
            ):
                context["dataset_index"] = dataset_index
                batch = batches_by_index[dataset_index]

                if batch["img"].shape[0] != 1:
                    raise ValueError("특징 수집은 batch size 1이어야 해.")

                previous_visits = list(visits)

                heatmaps = forward_heatmaps(
                    model, batch["img"].to(device)
                )

                if not torch.isfinite(heatmaps).all().item():
                    raise RuntimeError("예측 heatmap에 NaN/Inf가 있어.")

                if any(
                    current != previous + 1
                    for current, previous in zip(visits, previous_visits)
                ):
                    raise RuntimeError(
                        "각 MLP가 crop마다 정확히 한 번 실행돼야 해."
                    )

                if number == 1 or number % 25 == 0 or number == total:
                    print(
                        f"Activation/보정 특징 수집: {number}/{total}",
                        flush=True,
                    )

                del heatmaps

        if any(array is None for array in arrays):
            raise RuntimeError("일부 블록의 보정 특징을 수집하지 못했어.")

        if any(not np.isfinite(score).all() for score in scores):
            raise RuntimeError("Activation 점수에 NaN/Inf가 있어.")

        metadata.update({
            "importance": "activation",
            "ranking": "sum_crop(abs(sum_tokens(post_GELU)))",
            "forward_crops": total,
            "tokens_per_block": token_counts,
            "hidden_sizes": widths,
            "features": "post-GELU, fixed train crops",
            "feature_collection_seconds": time.perf_counter() - started,
        })

        completed = True
        return scores, feature_paths, metadata

    finally:
        for handle in handles:
            handle.remove()

        for module, training in original_modes:
            module.training = training

        # 파일을 닫은 뒤 기존 prune_mlps()에서 다시 읽도록 함
        try:
            for array in arrays:
                if array is not None:
                    try:
                        array.flush()
                    finally:
                        array._mmap.close()
        finally:
            if not completed:
                for path in feature_paths:
                    if path.exists():
                        path.unlink()
