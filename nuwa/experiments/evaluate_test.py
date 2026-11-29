"""선택이 끝난 validation 실험의 저장 모델을 공식 test split에서 평가합니다."""

import argparse
import copy
from pathlib import Path

from .common import (call_main, new_output, path, print_commands, read_json,
                     run_guarded, sha256, stamp, write_json)
from .references import resolve_reference, apply_reference


def prepare_test_subset(data_root, species, split_id):
    from ..species import normalize_species, species_slug
    names = normalize_species(species)
    data_root = path(data_root)
    annotation_root = data_root / "annotations"
    sources = {split: annotation_root / "ap10k-{}-split{}.json".format(split, split_id)
               for split in ("train", "val", "test")}
    datasets = {split: read_json(source) for split, source in sources.items()}
    test = datasets["test"]
    selected = {category["id"] for category in test["categories"]
                if names == ["all"] or category["name"].strip().casefold() in names}
    found_names = {c["name"].strip().casefold() for c in test["categories"] if c["id"] in selected}
    if not selected or (names != ["all"] and set(names) != found_names):
        raise ValueError("test split의 대상 종을 확인하세요.")
    annotations = [a for a in test["annotations"] if a["category_id"] in selected]
    if not annotations:
        raise ValueError("대상 종의 test annotation이 없습니다. validation으로 대체하지 않습니다.")
    image_ids = {a["image_id"] for a in annotations}
    images = [image for image in test["images"] if image["id"] in image_ids]
    if len(images) != len(image_ids):
        raise ValueError("test annotation과 이미지 기록이 일치하지 않습니다.")
    filenames = {image["file_name"] for image in images}
    for split in ("train", "val"):
        dataset = datasets[split]
        used_ids = {a["image_id"] for a in dataset["annotations"]}
        used_names = {image["file_name"] for image in dataset["images"] if image["id"] in used_ids}
        if image_ids & used_ids or filenames & used_names:
            raise ValueError("test 이미지가 공식 {}와 겹칩니다.".format(split))
    for image in images:
        if not (data_root / "data" / image["file_name"]).is_file():
            raise FileNotFoundError(data_root / "data" / image["file_name"])
    subset = copy.deepcopy(test)
    subset.update(images=images, annotations=annotations,
                  categories=[c for c in test["categories"] if c["id"] in selected])
    destination = annotation_root / "species" / species_slug(names) / "ap10k-test-split{}.json".format(split_id)
    if destination.exists():
        if read_json(destination) != subset:
            raise FileExistsError("다른 내용의 test subset을 덮어쓰지 않습니다: " + str(destination))
    else:
        write_json(destination, subset)
    return destination, {
        "raw_animal_annotations": len(annotations), "images": len(images),
        "official_train_val_image_overlap": 0,
        "source_annotation_sha256": {split: sha256(source) for split, source in sources.items()},
        "subset_sha256": sha256(destination),
    }


def selected_run(directory):
    directory = path(directory)
    comparison = read_json(directory / "comparison/comparison.json")
    if comparison.get("status") != "complete":
        raise ValueError("완료된 validation 비교를 선택하세요.")
    if comparison.get("protocol", {}).get("split", "val") != "val":
        raise ValueError("validation 실험 폴더를 지정하세요.")
    saved = read_json(directory / "experiment_settings.json")
    settings = saved["settings"]
    if (directory / "input_reference.json").is_file():
        reference = resolve_reference(directory / "input_reference.json", settings)
    else:
        reference = resolve_reference(settings["anchor"], settings)
    for key in ("anchor_sha256", "baseline_sha256", "config_sha256"):
        if saved.get(key) and saved[key] != reference[key]:
            raise ValueError("validation 이후 입력이 바뀌었습니다: " + key)
    settings = apply_reference(settings, reference)
    labels = [("activation", "act_comp"), ("taylor", "taylor_comp")]
    models = {}
    for label, alternate in labels:
        candidates = [directory / label / "edge.pth", directory / alternate / "edge.pth"]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            raise FileNotFoundError("저장된 {} 보정 모델이 없습니다.".format(label))
        models[label] = found
    return settings, models, reference


def execute(directory, output=None, prepare_only=False, dry_run=False, backend=call_main):
    directory = path(directory)
    settings, models, reference = selected_run(directory)
    if dry_run:
        print("선택된 validation 실험:", directory)
        print("모델:", {key: str(value) for key, value in models.items()})
        print("이 명령은 test annotation을 읽거나 평가하지 않았습니다.")
        return
    annotation, counts = prepare_test_subset(settings["data_root"], settings["species"], settings["split_id"])
    print("test subset:", annotation)
    print("원본 동물 annotation 수:", counts["raw_animal_annotations"], "/ 이미지 수:", counts["images"])
    if prepare_only:
        return counts
    output = new_output(output or directory / ("final_test_" + stamp()))
    write_json(output / "selected_experiment.json", {
        "validation_experiment": str(directory), "settings": settings,
        "anchor_reference": reference, "test_counts": counts,
        "note": "test 결과로 압축률/seed를 다시 선택하지 않습니다.",
    })
    command = ["compare", "--checkpoint", str(path(settings["checkpoint"])),
               "--anchor", str(path(settings["anchor"])), "--config", str(path(settings["config"])),
               "--data-root", str(path(settings["data_root"])), "--species", *settings["species"],
               "--split", "test", "--split-id", str(settings["split_id"]), "--ann-file", str(annotation),
               "--device", settings["device"], "--threads", str(settings["threads"]),
               "--seed", str(settings["seed"]), "--edge",
               *[label + "=" + str(model) for label, model in models.items()],
               "--out-dir", str(output / "comparison")]

    def operation():
        backend(command)
        result = read_json(output / "comparison/comparison.json")
        if result.get("status") != "complete":
            raise RuntimeError("test 평가가 완료되지 않았습니다.")
        write_json(output / "experiment_result.json", {
            "schema_version": 1, "completed": True, "smoke_test": False, "split": "test",
            "comparison": str(output / "comparison/comparison.md"),
        })
        print("test 평가 완료:", output / "comparison/comparison.md")
        return result
    return run_guarded(output, operation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="최종 선택한 validation 실험 폴더")
    parser.add_argument("--out-dir")
    parser.add_argument("--prepare-only", action="store_true", help="겹침 검사와 test subset 준비만 수행")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    return execute(args.run_dir, args.out_dir, args.prepare_only, args.dry_run)


if __name__ == "__main__":
    main()
