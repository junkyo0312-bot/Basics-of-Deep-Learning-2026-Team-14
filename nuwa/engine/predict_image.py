"""Run ViTPose / NuWa pose estimation and visualization on photos or COCO/AP-10K JSON."""


import argparse
from pathlib import Path

import cv2
import torch

from device_utils import resolve_device
from ..paths import DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_ROOT, resolve_input_file, resolve_project_path
from ..utils.console import CommandParser, command_output, display_path
from ..utils.io import atomic_json
from .infer import (
    IMAGE_EXTENSIONS,
    add_common_infer_arguments,
    boxes_for_frame,
    build_detector,
    infer_and_visualize_frame,
    load_inference_model,
    read_bgr_image,
    serialize_pose_results,
    validate_common_infer_args,
    write_bgr_image,
)


def get_args_parser():
    parser = CommandParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", "--img", dest="input",
                        help="Path to a single photo or a folder of photos")
    parser.add_argument("--json-file",
                        help="COCO/AP-10K annotation JSON with ground-truth bounding boxes (like top_down_img_demo.py)")
    parser.add_argument("--img-root",
                        help="Image root folder for --json-file (default: data/ap-10k/data)")
    parser.add_argument("--out",
                        help="Output image file path (for a single --input photo)")
    parser.add_argument("--out-dir",
                        help="Output folder for rendered images (default: outputs/predictions/images/<name>)")
    parser.add_argument("--max-images", type=int,
                        help="Optional maximum number of images to process (for folders or --json-file)")
    add_common_infer_arguments(parser)
    return parser


def _collect_image_tasks(args, parser):
    if bool(args.input) == bool(args.json_file):
        parser.error("Provide exactly one of --input (photo or folder) or --json-file (COCO/AP-10K JSON)")
    if args.max_images is not None and args.max_images <= 0:
        parser.error("max-images must be positive")
    if args.json_file:
        if args.out:
            parser.error("--out is only for a single --input photo; use --out-dir with --json-file")
        if args.bbox or args.detector != "none":
            parser.error("--json-file already supplies ground-truth boxes; omit --bbox and --detector")
        from xtcocotools.coco import COCO

        json_path = resolve_input_file(args.json_file, "--json-file")
        img_root = resolve_project_path(args.img_root) if args.img_root else (resolve_project_path(DEFAULT_DATA_ROOT) / "data")
        if not img_root.is_dir():
            parser.error("Image root directory not found: {} (pass --img-root)".format(img_root))
        coco = COCO(str(json_path))
        tasks = []
        for image_id in coco.imgs:
            image_info = coco.loadImgs(image_id)[0]
            image_path = img_root / image_info["file_name"]
            boxes = [{"bbox": coco.anns[ann_id]["bbox"]} for ann_id in coco.getAnnIds(image_id)]
            tasks.append({"path": image_path, "name": Path(image_info["file_name"]).name,
                          "boxes": boxes, "bbox_format": "xywh"})
            if args.max_images is not None and len(tasks) >= args.max_images:
                break
        if not tasks:
            parser.error("No images found in {}".format(json_path))
        return tasks, json_path.stem, False

    source = resolve_project_path(args.input)
    if not source.exists():
        parser.error("Input not found: {}".format(source))
    if source.is_file():
        return [{"path": source, "name": source.name, "boxes": None, "bbox_format": "xyxy"}], source.stem, True
    if args.out:
        parser.error("--out is only for a single photo; use --out-dir for a folder")
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if args.max_images is not None:
        files = files[:args.max_images]
    if not files:
        parser.error("No supported image files found in {}".format(source))
    return [{"path": p, "name": p.name, "boxes": None, "bbox_format": "xyxy"} for p in files], source.name, False


@command_output
def run(args, parser=None):
    parser = parser or get_args_parser()
    validate_common_infer_args(args, parser)
    tasks, default_name, is_single_file = _collect_image_tasks(args, parser)
    torch.set_num_threads(args.threads)
    try:
        device = resolve_device(args.device)
        model, info, dataset_name, dataset_info = load_inference_model(
            args.config, args.checkpoint, device=device, flip_test=not args.no_flip_test,
        )
        detector = build_detector(args, device)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.error(str(error))

    out_file = resolve_project_path(args.out) if args.out else None
    if out_file is not None:
        out_dir = out_file.parent
    elif args.out_dir:
        out_dir = resolve_project_path(args.out_dir)
    elif args.show and not args.save_json:
        out_dir = None
    else:
        out_dir = DEFAULT_OUTPUT_ROOT / "predictions" / "images" / default_name

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    print("Loaded {} checkpoint on {} ({} image(s))".format(
        info.get("stage", "ViTPose"), device, len(tasks)), flush=True)

    records = []
    saved_paths = []
    try:
        for index, task in enumerate(tasks, start=1):
            bgr = read_bgr_image(task["path"])
            if task["boxes"] is not None:
                person_results = task["boxes"]
            else:
                person_results = boxes_for_frame(bgr, explicit_bboxes=args.bbox, detector=detector)
            pose_results, vis_img = infer_and_visualize_frame(
                model,
                bgr,
                person_results,
                dataset_name,
                dataset_info,
                bbox_format=task["bbox_format"],
                bbox_thr=None,
                kpt_thr=args.kpt_thr,
                radius=args.radius,
                thickness=args.thickness,
            )
            destination = None
            if out_file is not None and is_single_file:
                destination = out_file
            elif out_dir is not None:
                destination = out_dir / ("vis_" + task["name"])
            if destination is not None:
                write_bgr_image(destination, vis_img)
                saved_paths.append(str(destination))
            if args.show:
                cv2.imshow("NuWa ViTPose", vis_img)
                key = cv2.waitKey(0) & 0xFF
                if key in (ord("q"), 27):
                    break
            records.append({
                "image": str(task["path"]),
                "output": str(destination) if destination is not None else None,
                "detections": serialize_pose_results(pose_results, dataset_info),
            })
            if index == 1 or index % 20 == 0 or index == len(tasks):
                print("Processed {}/{} image(s)".format(index, len(tasks)), flush=True)
    finally:
        if args.show:
            cv2.destroyAllWindows()

    json_output = None
    if args.save_json:
        json_output = (out_file.with_suffix(".json") if out_file is not None
                       else (out_dir or DEFAULT_OUTPUT_ROOT / "predictions" / "images" / default_name) / "predictions.json")
        atomic_json(json_output, {
            "checkpoint": str(resolve_project_path(args.checkpoint)),
            "stage": info.get("stage"),
            "config": str(resolve_project_path(args.config)),
            "images": records,
        })
        print("Saved predictions JSON:", display_path(json_output), flush=True)

    if len(saved_paths) == 1:
        print("Saved visualization:", display_path(saved_paths[0]), flush=True)
    elif saved_paths:
        print("Saved {} visualization(s) in: {}".format(len(saved_paths), display_path(out_dir)), flush=True)

    return {"images": len(records), "saved": saved_paths,
            "json": str(json_output) if json_output is not None else None}


def main(argv=None):
    parser = get_args_parser()
    return run(parser.parse_args(argv), parser)


if __name__ == "__main__":
    main()
