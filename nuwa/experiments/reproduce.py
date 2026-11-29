"""1단계: 기존 main.py로 재현하거나, 이미 끝난 재현 결과를 reference로 등록합니다."""

import argparse
from pathlib import Path

from .common import (CONTEXT_DEFAULTS, call_main, load_settings, new_output, path,
                     print_commands, run_guarded, source_hashes, write_json)
from .references import export_reference

DEFAULTS = dict(CONTEXT_DEFAULTS, pruning_rate=0.4, steps=10000, batch_size=1,
                mask_lr=1e-3, beta_lr=0.1, weight_decay=0.05, eval_every=1000,
                log_every=10, lr_scheduler="none", calibration_samples=128)


def commands(settings, directory, smoke=False):
    s, out = settings, path(directory)
    common = ["--config", str(path(s["config"])), "--data-root", str(path(s["data_root"])),
              "--device", s["device"], "--threads", str(s["threads"]), "--seed", str(s["seed"])]
    common_species = ["--species", *s["species"]]
    smoke_flag = ["--smoke-test"] if smoke else []
    return [
        ["prepare", "--config", str(path(s["config"])), "--data-root", str(path(s["data_root"])),
         *common_species, "--split", str(s["split_id"])],
        ["check-model", "--config", str(path(s["config"])), "--checkpoint", str(path(s["checkpoint"])),
         "--device", s["device"]],
        ["anchor", *common, *common_species, "--checkpoint", str(path(s["checkpoint"])),
         "--split", str(s["split_id"]), "--steps", str(s["steps"]), "--batch-size", str(s["batch_size"]),
         "--mask-lr", str(s["mask_lr"]), "--beta-lr", str(s["beta_lr"]),
         "--weight-decay", str(s["weight_decay"]), "--eval-every", str(s["eval_every"]),
         "--log-every", str(s["log_every"]), "--lr-scheduler", s["lr_scheduler"],
         "--out-dir", str(out / "anchor"), *smoke_flag],
        ["prune", *common, *common_species, "--anchor", str(out / "anchor/anchor.pth"),
         "--split-id", str(s["split_id"]), "--pruning-rate", str(s["pruning_rate"]),
         "--calibration-samples", str(s["calibration_samples"]), "--strategy", "optimize",
         "--out-dir", str(out / "ofp"), *smoke_flag],
        ["compare", *common, *common_species, "--checkpoint", str(path(s["checkpoint"])),
         "--anchor", str(out / "anchor/anchor.pth"), "--split-id", str(s["split_id"]),
         "--edge", "nuwa=" + str(out / "ofp/edge.pth"),
         "--out-dir", str(out / "comparison"), *smoke_flag],
    ]


def execute(settings, directory, from_run=None, smoke=False, dry_run=False, backend=call_main):
    directory = path(directory)
    if dry_run:
        if from_run:
            print("기존 결과를 등록합니다:", path(from_run))
            print("reference 저장 예정:", directory / "anchor_reference.json")
        else:
            print_commands(commands(settings, directory, smoke))
        return
    if from_run:
        # 기존 모델을 다시 학습하거나 복사하지 않습니다.
        from .references import resolve_reference
        reference = resolve_reference(from_run, settings, allow_smoke=smoke)
        new_output(directory)
        write_json(directory / "anchor_reference.json", reference)
        write_json(directory / "state.json", {"status": "registered_existing"})
        print("기존 재현 결과 등록 완료:", directory / "anchor_reference.json")
        print("선택된 SKP step:", reference.get("source_mask_step"))
        return reference
    for key in ("checkpoint", "config"):
        if not path(settings[key]).is_file():
            raise FileNotFoundError(path(settings[key]))
    new_output(directory)
    write_json(directory / "experiment_settings.json", {
        "settings": settings, "smoke_test": smoke, "source_sha256": source_hashes(),
        "method": "original main.py: prepare -> check-model -> anchor -> prune -> compare",
    })

    def operation():
        if backend is call_main:
            # 기존 derive가 설정하던 재현성 옵션을 동일하게 적용합니다.
            from ..utils.utils import set_seed
            set_seed(settings["seed"])
        completed = []
        for command in commands(settings, directory, smoke):
            print("\n=== 재현:", command[0], "===", flush=True)
            backend(command)
            completed.append(command[0])
            write_json(directory / "completed_stages.json", {"completed": completed})
        reference = export_reference(directory, directory / "anchor_reference.json", settings, allow_smoke=smoke)
        write_json(directory / "reproduction_result.json", {
            "schema_version": 1, "completed": True, "smoke_test": smoke,
            "anchor_reference": str(directory / "anchor_reference.json"),
            "comparison": str(directory / "comparison/comparison.md"),
            "external_target_reproduced": False,
        })
        print("\n재현 실행 완료. 외부 보고서의 AP 재현 여부는 결과를 비교해 판단하세요.")
        print("개량 실험 입력:", directory / "anchor_reference.json")
        print("선택된 SKP step:", reference.get("source_mask_step"))
        return reference
    return run_guarded(directory, operation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", help="실험 설정 JSON; 생략하면 horse / 0.4 / 원래 LR")
    parser.add_argument("--out-dir", required=True, help="새 결과 폴더")
    parser.add_argument("--from-run", help="기존 재현 폴더/anchor/reference 등록. 학습하지 않음")
    parser.add_argument("--device", help="예: cuda:0 또는 cpu")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="명령만 출력. 설치/GPU/데이터 불필요")
    args = parser.parse_args(argv)
    settings = load_settings(args.settings, DEFAULTS)
    if args.device:
        settings["device"] = args.device
    return execute(settings, args.out_dir, args.from_run, args.smoke_test, args.dry_run)


if __name__ == "__main__":
    main()
