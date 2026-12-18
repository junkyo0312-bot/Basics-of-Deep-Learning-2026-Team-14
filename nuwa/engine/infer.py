"""Shared photo and video pose inference helpers adapted from ViTPose/MMPose demos.

Supports unpruned ViTPose checkpoints, SKP anchors, NuWa-OFP pruned checkpoints
(Vanilla, Taylor, A3), and fine-tuned models via ``load_pose_checkpoint``.
"""


import copy
from pathlib import Path
import warnings

import cv2
import numpy as np
import torch

from device_utils import add_device_argument, resolve_device
from ..model.checkpoint import load_pose_checkpoint
from ..model.utils import pose_config
from ..paths import DEFAULT_CHECKPOINT, DEFAULT_CONFIG, resolve_input_file


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Torchvision Faster R-CNN COCO 91-class indices (1-indexed).
TORCHVISION_COCO_ANIMAL_IDS = {
    "bird": 16,
    "cat": 17,
    "dog": 18,
    "horse": 19,
    "sheep": 20,
    "cow": 21,
    "elephant": 22,
    "bear": 23,
    "zebra": 24,
    "giraffe": 25,
}
TORCHVISION_COCO_CLASS_IDS = dict(TORCHVISION_COCO_ANIMAL_IDS, person=1)


def add_common_infer_arguments(parser):
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help="Baseline, SKP anchor.pth, NuWa OFP edge.pth, or fine-tuned checkpoint")
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="ViTPose model config (default: ViTPose-B AP-10K)")
    parser.add_argument("--bbox", nargs=4, type=float, action="append",
                        metavar=("X1", "Y1", "X2", "Y2"),
                        help="Explicit bounding box in xyxy pixels (repeatable); default uses full frame")
    parser.add_argument("--detector", choices=("none", "torchvision", "mmdet"), default="none",
                        help="Optional automatic object detector (none = full frame or --bbox/--json-file)")
    parser.add_argument("--det-class", nargs="+", default=["animal"],
                        help="Target class(es) for --detector torchvision: animal, all, person, cat, dog, horse, ... or COCO IDs")
    parser.add_argument("--det-config", help="MMDetection config file (only with --detector mmdet)")
    parser.add_argument("--det-checkpoint", help="MMDetection checkpoint file/URL (only with --detector mmdet)")
    parser.add_argument("--det-cat-id", type=int, default=18,
                        help="1-indexed category ID for --detector mmdet (e.g., 16=cat, 17=dog, 18=horse)")
    parser.add_argument("--bbox-thr", type=float, default=0.5,
                        help="Minimum detector score threshold for keeping a bounding box")
    parser.add_argument("--kpt-thr", type=float, default=0.3,
                        help="Minimum keypoint confidence score to draw")
    parser.add_argument("--radius", type=int, default=4,
                        help="Keypoint circle radius for visualization")
    parser.add_argument("--thickness", type=int, default=1,
                        help="Skeleton link thickness for visualization")
    parser.add_argument("--no-flip-test", action="store_true",
                        help="Disable horizontal flip test-time augmentation for faster inference")
    parser.add_argument("--show", action="store_true",
                        help="Display visualization window while running")
    parser.add_argument("--save-json", action="store_true",
                        help="Also save predicted keypoints and boxes as JSON")
    add_device_argument(parser)
    parser.add_argument("--threads", type=int, default=1, help="CPU threads; default: 1")


def validate_common_infer_args(args, parser):
    if args.threads <= 0:
        parser.error("threads must be positive")
    if args.radius <= 0 or args.thickness <= 0:
        parser.error("radius and thickness must be positive")
    if not 0.0 <= args.bbox_thr <= 1.0:
        parser.error("bbox-thr must lie in [0, 1]")
    if not 0.0 <= args.kpt_thr <= 1.0:
        parser.error("kpt-thr must lie in [0, 1]")
    if args.bbox and args.detector != "none":
        parser.error("Use either explicit --bbox or --detector, not both")
    for box in (args.bbox or ()):
        if box[2] <= box[0] or box[3] <= box[1]:
            parser.error("--bbox requires x2 > x1 and y2 > y1")
    if args.detector == "mmdet" and (not args.det_config or not args.det_checkpoint):
        parser.error("--detector mmdet requires --det-config and --det-checkpoint")
    if args.detector == "torchvision":
        try:
            resolve_torchvision_class_ids(args.det_class)
        except ValueError as error:
            parser.error(str(error))


def resolve_torchvision_class_ids(class_specs):
    """Map class names/aliases/IDs to torchvision COCO 91-class IDs, or None for all."""
    if not class_specs:
        return set(TORCHVISION_COCO_ANIMAL_IDS.values())
    selected = set()
    for raw in class_specs:
        token = str(raw).strip().casefold()
        if token == "all":
            return None
        if token in ("animal", "animals"):
            selected.update(TORCHVISION_COCO_ANIMAL_IDS.values())
        elif token in TORCHVISION_COCO_CLASS_IDS:
            selected.add(TORCHVISION_COCO_CLASS_IDS[token])
        elif token.isdigit() and int(token) > 0:
            selected.add(int(token))
        else:
            known = ", ".join(["animal", "all"] + sorted(TORCHVISION_COCO_CLASS_IDS))
            raise ValueError("Unknown --det-class {!r}; choose from {} or positive integer COCO IDs".format(raw, known))
    return selected


def load_inference_model(config_path, checkpoint_path, device="auto", flip_test=True):
    """Load any ViTPose/NuWa checkpoint and attach config + DatasetInfo for MMPose inference."""
    from mmpose.datasets import DatasetInfo

    resolved_config = resolve_input_file(config_path, "--config")
    resolved_ckpt = resolve_input_file(checkpoint_path, "--checkpoint")
    resolved_device = resolve_device(device)
    cfg = copy.deepcopy(pose_config(resolved_config))
    if not flip_test and "test_cfg" in cfg.model:
        cfg.model.test_cfg["flip_test"] = False
    model, info = load_pose_checkpoint(cfg, resolved_ckpt, resolved_device)
    model.cfg = cfg

    dataset_name = cfg.data["test"]["type"]
    raw_info = cfg.data["test"].get("dataset_info", cfg.get("dataset_info", None))
    if raw_info is None:
        warnings.warn("Config is missing dataset_info; visualization falls back to dataset name.", UserWarning)
        dataset_info = None
    else:
        dataset_info = DatasetInfo(raw_info)
    return model, info, dataset_name, dataset_info


def build_detector(args, device):
    """Build an optional detector callable: bgr_image -> list[{'bbox': [x1, y1, x2, y2, score]}]."""
    if args.detector == "none":
        return None
    if args.detector == "torchvision":
        import torchvision

        allowed = resolve_torchvision_class_ids(args.det_class)
        det_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        det_model.to(device).eval()
        threshold = float(args.bbox_thr)

        @torch.no_grad()
        def detect(bgr_image):
            rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(device)
            output = det_model([tensor])[0]
            boxes = output["boxes"].detach().cpu().numpy()
            labels = output["labels"].detach().cpu().numpy()
            scores = output["scores"].detach().cpu().numpy()
            results = []
            for box, label, score in zip(boxes, labels, scores):
                if float(score) < threshold:
                    continue
                if allowed is not None and int(label) not in allowed:
                    continue
                results.append({"bbox": np.array([box[0], box[1], box[2], box[3], score], dtype=np.float32)})
            return results

        return detect

    if args.detector == "mmdet":
        try:
            from mmdet.apis import inference_detector, init_detector
        except (ImportError, ModuleNotFoundError) as error:
            raise RuntimeError(
                "mmdet is not installed in this environment. Use --detector torchvision, "
                "--detector none (full frame), or explicit --bbox instead."
            ) from error
        from mmpose.apis import process_mmdet_results

        det_config = str(resolve_input_file(args.det_config, "--det-config"))
        det_model = init_detector(det_config, args.det_checkpoint, device=str(device))
        cat_id = int(args.det_cat_id)
        threshold = float(args.bbox_thr)

        def detect(bgr_image):
            raw = inference_detector(det_model, bgr_image)
            candidates = process_mmdet_results(raw, cat_id)
            return [item for item in candidates if len(item["bbox"]) < 5 or float(item["bbox"][4]) >= threshold]

        return detect

    raise ValueError("Unknown detector: {}".format(args.detector))


def boxes_for_frame(bgr_image, explicit_bboxes=None, detector=None):
    """Return top-down person_results in xyxy format for one BGR image/frame."""
    if explicit_bboxes:
        return [{"bbox": np.asarray(box, dtype=np.float32)} for box in explicit_bboxes]
    if detector is not None:
        return detector(bgr_image)
    height, width = bgr_image.shape[:2]
    return [{"bbox": np.array([0.0, 0.0, float(width), float(height)], dtype=np.float32)}]


def read_bgr_image(image_path):
    """Read an image into BGR uint8 numpy array, supporting non-ASCII Windows paths."""
    raw = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to read image: {}".format(image_path))
    return image


def write_bgr_image(image_path, image):
    """Write a BGR uint8 numpy array to disk, supporting non-ASCII Windows paths."""
    target = Path(image_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError("Failed to encode output image: {}".format(target))
    encoded.tofile(str(target))


def infer_and_visualize_frame(model, bgr_image, person_results, dataset_name, dataset_info, *,
                              bbox_format="xyxy", bbox_thr=None, kpt_thr=0.3,
                              radius=4, thickness=1, bbox_color="green"):
    """Run top-down pose inference and draw keypoints/skeleton onto a BGR frame."""
    from mmpose.apis import inference_top_down_pose_model, vis_pose_result

    if not person_results:
        return [], bgr_image.copy()

    pose_results, _ = inference_top_down_pose_model(
        model,
        bgr_image,
        person_results,
        bbox_thr=bbox_thr,
        format=bbox_format,
        dataset=dataset_name,
        dataset_info=dataset_info,
        return_heatmap=False,
        outputs=None,
    )
    vis_img = vis_pose_result(
        model,
        bgr_image,
        pose_results,
        radius=radius,
        thickness=thickness,
        kpt_score_thr=kpt_thr,
        bbox_color=bbox_color,
        dataset=dataset_name,
        dataset_info=dataset_info,
        show=False,
        out_file=None,
    )
    return pose_results, vis_img


def serialize_pose_results(pose_results, dataset_info=None):
    """Convert MMPose inference outputs to plain JSON-serializable dictionaries."""
    names = None
    if dataset_info is not None and getattr(dataset_info, "keypoint_id2name", None):
        names = [dataset_info.keypoint_id2name[idx] for idx in sorted(dataset_info.keypoint_id2name)]
    serialized = []
    for item in pose_results:
        bbox = np.asarray(item["bbox"], dtype=float).tolist()
        keypoints = np.asarray(item["keypoints"], dtype=float).tolist()
        entry = {"bbox_xyxy": bbox, "keypoints": keypoints}
        if names is not None and len(names) == len(keypoints):
            entry["keypoint_names"] = names
        serialized.append(entry)
    return serialized
