"""재현 결과와 기존 anchor를 명시적인 입력 계약으로 연결합니다."""

from pathlib import Path

from .common import CONTEXT_DEFAULTS, path, portable, read_json, sha256, write_json


def _record_path(recorded, fallback):
    if recorded and path(recorded).exists():
        return path(recorded)
    return path(fallback)


def resolve_reference(value, context=None, allow_smoke=False):
    context = dict(CONTEXT_DEFAULTS, **(context or {}))
    source = path(value)
    if not source.exists():
        raise FileNotFoundError("재현 결과/anchor를 찾지 못했습니다: " + str(source))
    record = {}
    expected_anchor_hash = None
    if source.is_dir() and (source / "anchor_reference.json").is_file():
        source = source / "anchor_reference.json"
    if source.is_file() and source.suffix == ".json":
        reference = read_json(source)
        if reference.get("kind") != "nuwa_anchor_reference" or reference.get("schema_version") != 1:
            raise ValueError("지원하지 않는 anchor reference JSON입니다.")
        record = reference
        anchor = path(reference["anchor"])
        expected_anchor_hash = reference["anchor_sha256"]
    elif source.is_dir():
        if (source / "anchor/anchor.pth").is_file():
            anchor = source / "anchor/anchor.pth"
        elif (source / "anchor.pth").is_file():
            anchor = source / "anchor.pth"
        else:
            raise FileNotFoundError("폴더에서 anchor.pth를 찾지 못했습니다: " + str(source))
    elif source.suffix == ".pth":
        anchor = source
    else:
        raise ValueError("재현 폴더, anchor_reference.json 또는 anchor.pth를 지정하세요.")
    if not anchor.is_file():
        raise FileNotFoundError("reference에 기록된 anchor가 없습니다: " + str(anchor))
    report_path = anchor.parent / "anchor_report.json"
    if report_path.is_file():
        header = read_json(report_path)
    elif record:
        header = record
    else:
        # 단독 pth만 받은 경우: GPU 없이 원본 프로젝트 로더로 메타데이터 확인.
        from ..model.checkpoint import checkpoint_header
        header = checkpoint_header(anchor)
    if header.get("stage") != "NuWa-SKP-anchor":
        raise ValueError("SKP anchor가 아닌 checkpoint입니다.")
    training_path = anchor.parent / "run_config.json"
    training = read_json(training_path) if training_path.is_file() else {}
    anchor_hash = sha256(anchor)
    if expected_anchor_hash is not None and expected_anchor_hash != anchor_hash:
        raise ValueError("anchor 파일이 reference 생성 이후 변경되었습니다.")
    config = _record_path(record.get("config") or header.get("config_path") or training.get("config"), context["config"])
    baseline = _record_path(record.get("checkpoint") or header.get("base_checkpoint") or training.get("checkpoint"), context["checkpoint"])
    data_root = _record_path(record.get("data_root") or training.get("data_root"), context["data_root"])
    for target in (config, baseline):
        if not target.is_file():
            raise FileNotFoundError("필수 입력이 없습니다: " + str(target))
    baseline_hash, config_hash = sha256(baseline), sha256(config)
    expected_base = record.get("baseline_sha256") or header.get("base_checkpoint_sha256")
    if expected_base and baseline_hash != expected_base:
        raise ValueError("현재 원본 가중치가 anchor 생성에 사용한 가중치와 다릅니다.")
    if record.get("config_sha256") and config_hash != record["config_sha256"]:
        raise ValueError("모델 config가 reference 생성 이후 변경되었습니다.")
    smoke = bool(record.get("source_smoke_test", header.get("source_smoke_test", False)))
    if smoke and not allow_smoke:
        raise ValueError("smoke anchor는 정식 개선 실험에 사용할 수 없습니다.")
    species = record.get("species") or header.get("species") or training.get("species")
    split_id = record.get("split_id") or header.get("split") or training.get("split")
    if not species or split_id not in (1, 2, 3):
        raise ValueError("anchor의 종/split 메타데이터가 없습니다.")
    if isinstance(species, str):
        species = [species]
    return {
        "schema_version": 1, "kind": "nuwa_anchor_reference", "stage": "NuWa-SKP-anchor",
        "source_reference": portable(source), "anchor": portable(anchor), "anchor_sha256": anchor_hash,
        "checkpoint": portable(baseline), "baseline_sha256": baseline_hash,
        "config": portable(config), "config_sha256": config_hash, "data_root": portable(data_root),
        "species": species, "split_id": split_id, "source_smoke_test": smoke,
        "source_mask_step": record.get("source_mask_step", header.get("source_mask_step")),
        "source_mask_val_ap": record.get("source_mask_val_ap", header.get("source_mask_val_ap")),
        "baseline_val_ap": record.get("baseline_val_ap", header.get("baseline_val_ap")),
        "training_settings": record.get("training_settings", training),
        "external_target_reproduced": False,
    }


def export_reference(value, destination, context=None, allow_smoke=False):
    reference = resolve_reference(value, context, allow_smoke)
    write_json(destination, reference)
    return reference


def apply_reference(settings, reference):
    result = dict(settings)
    for name in ("anchor", "checkpoint", "config", "data_root", "species", "split_id"):
        result[name] = reference[name]
    return result
