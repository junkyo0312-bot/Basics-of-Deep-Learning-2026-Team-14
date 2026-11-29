"""기존 main.py OFP 수집 지점에 연결하는 실행 범위 한정 어댑터."""

from .data import collect_activation_and_calibration
from .taylor import collect_pose_taylor_scores

def make_ofp_feature_collector(
    fixed_crops,
    importance,
    shared_cache,
    feature_dir,
):
    """
    기존 collect_training_features()와 같은 호출 형식의 함수를 반환.

    importance:
        "activation" 또는 "taylor"

    shared_cache:
        두 방식이 공유하는 dict.
        동일한 MHA 모델에서 계산한 활성값 점수와 보정 특징을 보관.

    feature_dir:
        두 방식의 실행이 끝날 때까지 유지할 임시 특징 폴더.
    """
    import time
    from pathlib import Path

    from nuwa.model.vit import hidden_sizes
    from nuwa.species import normalize_species
    from nuwa.utils.io import frozen_state_sha256

    if importance not in ("activation", "taylor"):
        raise ValueError("importance는 activation 또는 taylor여야 해.")

    def collector(
        cfg,
        model,
        args,
        species,
        split_id,
        token_counts,
        directory,
        train_loader=None,
    ):
        """
        main.py prune이 MHA 압축과 MLP 예산 계산을 마친 뒤 호출.
        """
        started = time.perf_counter()
        fixed_metadata = fixed_crops["metadata"]

        # 이번 실험은 고정한 train crop만 사용
        if train_loader is not None:
            raise ValueError("별도 loader 대신 고정한 crop을 사용해야 해.")

        if getattr(args, "smoke_test", False):
            raise ValueError(
                "이 수집 함수는 고정 crop 비교용이야. "
                "기존 --smoke-test와 함께 사용하지 말아줘."
            )

        if getattr(args, "strategy", "optimize") != "optimize":
            raise ValueError("이번 비교는 기존 FC2 보정을 유지해야 해.")

        if fixed_metadata.get("source_split") != "train":
            raise ValueError("중요도와 보정에는 train crop만 사용해야 해.")

        if (
            normalize_species(species)
            != normalize_species(fixed_metadata["species"])
            or int(split_id) != fixed_metadata["split_id"]
            or int(args.seed) != fixed_metadata["seed"]
        ):
            raise ValueError("고정 crop과 OFP의 종·split·seed가 달라.")

        expected_calibration_count = min(
            int(args.calibration_samples),
            fixed_metadata["train_animals"],
        )

        if (
            expected_calibration_count
            != fixed_metadata["calibration_crops"]
        ):
            raise ValueError("고정 crop과 OFP의 보정 crop 수가 달라.")

        # MHA 압축 이후 전체 모델 상태를 식별
        state_keys = list(model.state_dict())
        model_hash = frozen_state_sha256(model, state_keys)
        reused_features = bool(shared_cache)

        if shared_cache:
            if shared_cache["model_sha256"] != model_hash:
                raise ValueError(
                    "두 방식의 MHA 압축 이후 모델이 달라. "
                    "동일 조건 비교를 중단했어."
                )

            if shared_cache["hidden_sizes"] != hidden_sizes(model):
                raise ValueError("두 방식의 MLP 중간 폭이 달라.")

        else:
            # 최초 한 번만 활성값 점수와 보정 특징 수집
            activation_scores, paths, collection_metadata = (
                collect_activation_and_calibration(
                    model,
                    fixed_crops,
                    feature_dir,
                )
            )

            if (
                list(collection_metadata["tokens_per_block"])
                != list(token_counts)
            ):
                raise ValueError("기존 OFP가 측정한 토큰 수와 달라.")

            if frozen_state_sha256(model, state_keys) != model_hash:
                raise RuntimeError("특징 수집 중 모델 상태가 바뀌었어.")

            shared_cache.update({
                "model_sha256": model_hash,
                "hidden_sizes": hidden_sizes(model),
                "activation_scores": activation_scores,
                "feature_paths": paths,
                "collection_metadata": collection_metadata,
            })

        paths = shared_cache["feature_paths"]

        if any(not Path(path).is_file() for path in paths):
            raise FileNotFoundError("공통 FC2 보정 특징 파일이 없어.")

        metadata = dict(shared_cache["collection_metadata"])

        if importance == "activation":
            scores = [
                score.copy()
                for score in shared_cache["activation_scores"]
            ]

        else:
            # 동일한 MHA 모델 + 동일한 train crop에서 gradient 계산
            scores, taylor_metadata = collect_pose_taylor_scores(
                model,
                fixed_crops["ranking_batches"],
                expected_count=fixed_metadata["ranking_crops"],
            )
            metadata.update(taylor_metadata)

            if frozen_state_sha256(model, state_keys) != model_hash:
                raise RuntimeError("Taylor 계산 중 모델 상태가 바뀌었어.")

        metadata.update({
            "importance": importance,
            "batch_size": 1,
            "scoring_model_sha256": model_hash,
            "calibration_features_reused": reused_features,
            "weights_and_buffers_unchanged": True,
            "collector_seconds": time.perf_counter() - started,
        })

        # 기존 OFP가 기대하는 반환 형식
        return scores, paths, metadata

    return collector


def run_main_with_collector(command, collector, importance=None):
    import importlib

    entry = importlib.import_module("main")
    pruning_module = importlib.import_module("nuwa.method.pruning")

    # 원본 코드와 Taylor 패치 버전의 호출 지점 모두 지원
    names = [
        name
        for name in ("collect_training_features", "collect_ofp_features")
        if hasattr(pruning_module, name)
    ]

    if not names:
        raise RuntimeError("OFP의 특징 수집 연결 지점을 찾지 못했어.")

    original_functions = {
        name: getattr(pruning_module, name)
        for name in names
    }

    command = list(command)

    # 해당 CLI 옵션이 이미 구현된 코드라면 명시적으로 전달
    if importance is not None:
        parser = pruning_module.get_args_parser()
        if "--importance" in parser._option_string_actions:
            command += ["--importance", importance]

    try:
        for name in names:
            setattr(pruning_module, name, collector)

        return entry.main(command)

    finally:
        for name, original in original_functions.items():
            setattr(pruning_module, name, original)


def check_matched_ofp_reports(activation_report, taylor_report):
    """점수 종류 외의 비교 조건이 일치하는지 확인."""
    structural_keys = (
        "source_anchor_sha256",
        "target_pruning_rate",
        "anchor_hidden_sizes",
        "hidden_sizes",
        "after_attention_profile",
        "attention",
        "attention_svd_applied",
        "mlp_strategy",
    )

    for key in structural_keys:
        if activation_report[key] != taylor_report[key]:
            raise ValueError(f"두 실험의 구조적 조건이 달라: {key}")

    first = activation_report["calibration"]
    second = taylor_report["calibration"]

    input_keys = (
        "annotation_sha256",
        "ranking_dataset_indices",
        "calibration_dataset_indices",
        "ranking_input_sha256",
        "calibration_input_sha256",
        "scoring_model_sha256",
    )

    for key in input_keys:
        if first[key] != second[key]:
            raise ValueError(f"두 실험의 입력 또는 모델이 달라: {key}")

    if first["importance"] != "activation":
        raise ValueError("Activation 점수 경로가 적용되지 않았어.")

    if second["importance"] != "taylor":
        raise ValueError("Taylor 점수 경로가 적용되지 않았어.")

    print("동일 anchor·MHA·MLP 폭·입력·보정 조건 확인 완료!")
