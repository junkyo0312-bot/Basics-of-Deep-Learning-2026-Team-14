"""Run ViTPose / NuWa pose estimation and visualization on a video file."""


import argparse
import time

import cv2
import torch

from device_utils import resolve_device
from ..paths import DEFAULT_OUTPUT_ROOT, resolve_input_file, resolve_project_path
from ..utils.console import CommandParser, command_output, display_path
from ..utils.io import atomic_json
from .infer import (
    add_common_infer_arguments,
    boxes_for_frame,
    build_detector,
    infer_and_visualize_frame,
    load_inference_model,
    serialize_pose_results,
    validate_common_infer_args,
)


def get_args_parser():
    parser = CommandParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", "--video", "--video-path", dest="input",
                        help="Path to the input video file (e.g., .mp4, .avi, .mov)")
    parser.add_argument("--out",
                        help="Output video file path (e.g., outputs/vis_horse.mp4)")
    parser.add_argument("--out-dir",
                        help="Output folder for rendered video (default: outputs/predictions/videos)")
    parser.add_argument("--max-frames", type=int,
                        help="Optional maximum number of processed frames")
    parser.add_argument("--stride", type=int, default=1,
                        help="Process every N-th frame (default: 1 = every frame)")
    add_common_infer_arguments(parser)
    return parser


@command_output
def run(args, parser=None):
    parser = parser or get_args_parser()
    validate_common_infer_args(args, parser)
    if not args.input:
        parser.error("--input is required (path to a video file)")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("max-frames must be positive")
    if args.stride <= 0:
        parser.error("stride must be positive")

    torch.set_num_threads(args.threads)
    try:
        video_path = resolve_input_file(args.input, "--input")
        device = resolve_device(args.device)
        model, info, dataset_name, dataset_info = load_inference_model(
            args.config, args.checkpoint, device=device, flip_test=not args.no_flip_test,
        )
        detector = build_detector(args, device)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.error(str(error))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        parser.error("Failed to open video file: {}".format(video_path))

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 25.0
    out_fps = fps / args.stride
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if args.out:
        out_video = resolve_project_path(args.out)
    elif args.out_dir:
        out_video = resolve_project_path(args.out_dir) / ("vis_" + video_path.stem + ".mp4")
    elif args.show and not args.save_json:
        out_video = None
    else:
        out_video = DEFAULT_OUTPUT_ROOT / "predictions" / "videos" / ("vis_" + video_path.stem + ".mp4")

    writer = None
    if out_video is not None:
        out_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video), fourcc, out_fps, size)
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Failed to create output video writer: {}".format(out_video))

    print("Loaded {} checkpoint on {} | video {}x{} @ {:.2f} fps{}".format(
        info.get("stage", "ViTPose"), device, size[0], size[1], fps,
        " ({} frames)".format(total_frames) if total_frames > 0 else ""), flush=True)

    frame_records = []
    frame_index = 0
    processed = 0
    started = time.perf_counter()
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % args.stride != 0:
                frame_index += 1
                continue
            person_results = boxes_for_frame(frame, explicit_bboxes=args.bbox, detector=detector)
            pose_results, vis_frame = infer_and_visualize_frame(
                model,
                frame,
                person_results,
                dataset_name,
                dataset_info,
                bbox_format="xyxy",
                bbox_thr=None,
                kpt_thr=args.kpt_thr,
                radius=args.radius,
                thickness=args.thickness,
            )
            if writer is not None:
                writer.write(vis_frame)
            if args.show:
                cv2.imshow("NuWa ViTPose Video", vis_frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if args.save_json:
                frame_records.append({
                    "frame_index": frame_index,
                    "detections": serialize_pose_results(pose_results, dataset_info),
                })
            processed += 1
            frame_index += 1
            if processed == 1 or processed % 25 == 0:
                print("Processed {} frame(s)...".format(processed), flush=True)
            if args.max_frames is not None and processed >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - started, 1e-9)
    print("Finished {} frame(s) in {:.2f}s ({:.2f} FPS)".format(
        processed, elapsed, processed / elapsed), flush=True)

    json_output = None
    if args.save_json:
        json_output = (out_video.with_suffix(".json") if out_video is not None
                       else DEFAULT_OUTPUT_ROOT / "predictions" / "videos" / (video_path.stem + ".json"))
        atomic_json(json_output, {
            "checkpoint": str(resolve_project_path(args.checkpoint)),
            "stage": info.get("stage"),
            "config": str(resolve_project_path(args.config)),
            "video": str(video_path),
            "fps": fps,
            "output_fps": out_fps,
            "stride": args.stride,
            "frames": frame_records,
        })
        print("Saved predictions JSON:", display_path(json_output), flush=True)

    if out_video is not None:
        print("Saved video:", display_path(out_video), flush=True)

    return {
        "frames_processed": processed,
        "output_video": str(out_video) if out_video is not None else None,
        "json": str(json_output) if json_output is not None else None,
    }


def main(argv=None):
    parser = get_args_parser()
    return run(parser.parse_args(argv), parser)


if __name__ == "__main__":
    main()
