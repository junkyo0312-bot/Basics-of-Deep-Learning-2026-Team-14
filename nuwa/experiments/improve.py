"""2단계: 동일 anchor에서 Activation/Taylor OFP를 비교합니다. SKP는 실행하지 않습니다."""

import argparse
import copy
import gc
import tempfile
import time

from .common import (CONTEXT_DEFAULTS, call_main, load_settings, new_output, path,
                     print_commands, read_json, run_guarded, source_hashes, write_json)
from .references import apply_reference, resolve_reference
from .data import collect_fixed_train_crops
from .ofp import make_ofp_feature_collector, run_main_with_collector, check_matched_ofp_reports
from .checks import validate_pose_taylor

DEFAULTS = dict(CONTEXT_DEFAULTS, pruning_rate=0.4, importance_samples=None,
                calibration_samples=128, skip_attention=False, strategy="optimize")


def variants(diagnostic=False):
    if diagnostic:
        return [("act_slice", "activation", "prune"), ("act_comp", "activation", "optimize"),
                ("taylor_slice", "taylor", "prune"), ("taylor_comp", "taylor", "optimize")]
    return [("activation", "activation", "optimize"), ("taylor", "taylor", "optimize")]


def commands(settings, directory, diagnostic=False):
    s, out = settings, path(directory)
    common = ["--anchor", str(path(s["anchor"])), "--config", str(path(s["config"])),
              "--data-root", str(path(s["data_root"])), "--species", *s["species"],
              "--split-id", str(s["split_id"]), "--pruning-rate", str(s["pruning_rate"]),
              "--calibration-samples", str(s["calibration_samples"]), "--device", s["device"],
              "--threads", str(s["threads"]), "--seed", str(s["seed"])]
    if s["skip_attention"]:
        common.append("--skip-attention")
    result = [["prune", *common, "--strategy", strategy, "--out-dir", str(out / label)]
              for label, importance, strategy in variants(diagnostic)]
    result.append([
        "compare", "--checkpoint", str(path(s["checkpoint"])), "--anchor", str(path(s["anchor"])),
        "--config", str(path(s["config"])), "--data-root", str(path(s["data_root"])),
        "--species", *s["species"], "--split", "val", "--split-id", str(s["split_id"]),
        "--device", s["device"], "--threads", str(s["threads"]), "--seed", str(s["seed"]),
        "--edge", *[label + "=" + str(out / label / "edge.pth") for label, _, _ in variants(diagnostic)],
        "--out-dir", str(out / "comparison"),
    ])
    return result


def default_backend(command, collector=None, importance=None):
    if collector is None:
        return call_main(command)
    return run_main_with_collector(command, collector, importance)


def model_digest(model):
    from ..utils.io import frozen_state_sha256
    return frozen_state_sha256(model, list(model.state_dict()))


def paired_collector(base, importance, strategy, cache, digest=model_digest):
    """보정 전후에는 뉴런 점수까지 재사용. 실제 압축 strategy는 변경하지 않습니다."""
    def collect(cfg, model, args, species, split_id, token_counts, directory, train_loader=None):
        if importance in cache:
            saved = cache[importance]
            if digest(model) != saved["metadata"]["scoring_model_sha256"]:
                raise ValueError("보정 전후의 MHA 모델이 다릅니다.")
            if list(token_counts) != list(saved["metadata"]["tokens_per_block"]):
                raise ValueError("보정 전후의 토큰 수가 다릅니다.")
            scores = [score.copy() for score in saved["scores"]]
            paths = list(saved["paths"])
            metadata = copy.deepcopy(saved["metadata"])
            metadata.update(ranking_scores_reused=True, calibration_features_reused=True)
        else:
            # 수집에서는 보정 특징도 확보하되, 원본 args.strategy는 그대로 둡니다.
            collecting_args = copy.copy(args)
            collecting_args.strategy = "optimize"
            scores, paths, metadata = base(cfg, model, collecting_args, species, split_id,
                                            token_counts, directory, train_loader=train_loader)
            cache[importance] = {"scores": [x.copy() for x in scores], "paths": list(paths),
                                 "metadata": copy.deepcopy(metadata)}
            metadata["ranking_scores_reused"] = False
        metadata["fc2_compensation_enabled"] = strategy == "optimize"
        return scores, paths, metadata
    return collect


def verify_reports(reports, diagnostic=False):
    if not diagnostic:
        check_matched_ofp_reports(reports["activation"], reports["taylor"])
        return
    reference = reports["act_slice"]
    for label, report in reports.items():
        for key in ("source_anchor_sha256", "target_pruning_rate", "hidden_sizes",
                    "after_attention_profile", "attention"):
            if report[key] != reference[key]:
                raise ValueError("공통 구조 불일치: {} / {}".format(label, key))
        for key in ("ranking_input_sha256", "calibration_input_sha256", "scoring_model_sha256"):
            if report["calibration"][key] != reference["calibration"][key]:
                raise ValueError("공통 입력 불일치: {} / {}".format(label, key))
    for prefix in ("act", "taylor"):
        first, second = reports[prefix + "_slice"], reports[prefix + "_comp"]
        if [x["kept_indices"] for x in first["mlp"]] != [x["kept_indices"] for x in second["mlp"]]:
            raise ValueError(prefix + ": 보정 전후 선택 뉴런이 다릅니다.")


def execute(settings, reference_value, directory, diagnostic=False, dry_run=False,
            backend=default_backend, crop_collector=None, collector_factory=None,
            numerical_check=None, digest=model_digest):
    reference = resolve_reference(reference_value, settings)
    settings = apply_reference(settings, reference)
    if settings["strategy"] != "optimize":
        raise ValueError("기본 비교는 FC2 보정을 유지합니다. 보정 진단에는 --diagnostic을 쓰세요.")
    planned = commands(settings, directory, diagnostic)
    if dry_run:
        print("중요도 crop:", settings["importance_samples"] or "전체 train")
        print("아래 prune 명령에는 해당 프로세스 안에서만 점수 수집 어댑터를 적용합니다.")
        print_commands(planned)
        return
    crop_collector = crop_collector or collect_fixed_train_crops
    collector_factory = collector_factory or make_ofp_feature_collector
    numerical_check = numerical_check or validate_pose_taylor
    directory = new_output(directory)
    write_json(directory / "input_reference.json", reference)
    write_json(directory / "experiment_settings.json", {
        "schema_version": 1, "settings": settings, "diagnostic": diagnostic,
        "anchor_sha256": reference["anchor_sha256"], "baseline_sha256": reference["baseline_sha256"],
        "config_sha256": reference["config_sha256"], "source_sha256": source_hashes(),
        "timing_note": "공통 특징/점수를 재사용하므로 명령 시간은 독립적인 전체 OFP 속도 비교용이 아닙니다.",
    })

    def operation():
        numerical_check()
        if reference.get("source_mask_step") == 0:
            print("참고: 이 anchor는 step 0 초기 마스크가 선택된 파일입니다.", flush=True)
        fixed = crop_collector(settings)
        write_json(directory / "fixed_crops_metadata.json", fixed["metadata"])
        reports, durations, shared, score_cache = {}, {}, {}, {}
        with tempfile.TemporaryDirectory(prefix="nuwa_ofp_features_") as feature_directory:
            for (label, importance, strategy), command in zip(variants(diagnostic), planned[:-1]):
                print("\n=== {} ===".format(label), flush=True)
                base = collector_factory(fixed, importance, shared, feature_directory)
                collector = paired_collector(base, importance, strategy, score_cache, digest)
                started = time.perf_counter()
                backend(command, collector=collector, importance=importance)
                durations[label] = time.perf_counter() - started
                report_path = directory / label / "ofp_report.json"
                report = read_json(report_path)
                report.update(importance=importance, importance_samples=settings["importance_samples"])
                write_json(report_path, report)
                reports[label] = report
                write_json(directory / label / "collection_metadata.json", report["calibration"])
                if importance == "taylor":
                    old, new = directory / label / "activation_scores.npz", directory / label / "taylor_scores.npz"
                    if old.is_file() and not new.exists():
                        old.rename(new)
                gc.collect()
                if backend is default_backend:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            verify_reports(reports, diagnostic)
            write_json(directory / "matched_conditions.json", {
                "passed": True, "same_anchor": True, "same_mha_model": True,
                "same_mlp_widths": True, "same_ranking_inputs": True,
                "same_calibration_features": True,
                "same_neurons_within_each_before_after_pair": diagnostic,
            })
        del fixed, shared, score_cache
        gc.collect()
        started = time.perf_counter()
        backend(planned[-1])
        durations["comparison"] = time.perf_counter() - started
        summary = read_json(directory / "comparison/comparison.json")
        if summary.get("status") != "complete":
            raise RuntimeError("validation 비교가 완료되지 않았습니다.")
        result = {"schema_version": 1, "completed": True, "smoke_test": False,
                  "diagnostic": diagnostic, "command_seconds": durations,
                  "comparison": str(directory / "comparison/comparison.md")}
        write_json(directory / "experiment_result.json", result)
        print("\n개량 비교 완료:", directory, flush=True)
        return result
    return run_guarded(directory, operation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="anchor_reference.json / 기존 재현 폴더 / anchor.pth")
    parser.add_argument("--settings", help="실험 설정 JSON")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--pruning-rate", type=float)
    parser.add_argument("--diagnostic", action="store_true", help="각 방식의 보정 전/후 4개 모델 비교")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    settings = load_settings(args.settings, DEFAULTS)
    for name in ("device", "seed", "pruning_rate"):
        value = getattr(args, name)
        if value is not None:
            settings[name] = value
    # CLI override도 동일하게 검사합니다.
    if settings["seed"] < 0 or not 0 < settings["pruning_rate"] < 1:
        parser.error("seed 또는 pruning-rate를 확인하세요.")
    return execute(settings, args.reference, args.out_dir, args.diagnostic, args.dry_run)


if __name__ == "__main__":
    main()
