"""Unit tests for photo and video pose inference CLI and helpers (no dataset or weights needed)."""


from pathlib import Path
import tempfile
import unittest

import numpy as np

from ..engine import infer


class InferHelperChecks(unittest.TestCase):
    def test_main_registers_predict_image_and_predict_video(self):
        import main

        parser = main.get_args_parser()
        img_args = parser.parse_args([
            "predict-image", "--input", "photo.jpg", "--checkpoint", "edge.pth",
            "--bbox", "10", "20", "100", "200", "--kpt-thr", "0.4", "--no-flip-test", "--save-json",
        ])
        self.assertEqual(img_args.command, "predict-image")
        self.assertEqual(img_args.input, "photo.jpg")
        self.assertEqual(img_args.checkpoint, "edge.pth")
        self.assertEqual(img_args.bbox, [[10.0, 20.0, 100.0, 200.0]])
        self.assertEqual(img_args.device, "auto")
        self.assertTrue(img_args.no_flip_test)
        self.assertTrue(img_args.save_json)

        vid_args = parser.parse_args([
            "predict-video", "--input", "clip.mp4", "--checkpoint", "edge.pth",
            "--detector", "torchvision", "--det-class", "dog", "horse", "--stride", "2", "--max-frames", "10",
        ])
        self.assertEqual(vid_args.command, "predict-video")
        self.assertEqual(vid_args.input, "clip.mp4")
        self.assertEqual(vid_args.detector, "torchvision")
        self.assertEqual(vid_args.det_class, ["dog", "horse"])
        self.assertEqual(vid_args.stride, 2)
        self.assertEqual(vid_args.max_frames, 10)
        self.assertEqual(vid_args.device, "auto")

    def test_resolve_torchvision_class_ids(self):
        self.assertEqual(infer.resolve_torchvision_class_ids(["animal"]), set(infer.TORCHVISION_COCO_ANIMAL_IDS.values()))
        self.assertEqual(infer.resolve_torchvision_class_ids(["dog", "horse"]), {18, 19})
        self.assertEqual(infer.resolve_torchvision_class_ids(["17", "cat"]), {17})
        self.assertIsNone(infer.resolve_torchvision_class_ids(["all"]))
        with self.assertRaises(ValueError):
            infer.resolve_torchvision_class_ids(["dragon"])

    def test_boxes_for_frame_full_explicit_and_detector(self):
        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        full = infer.boxes_for_frame(frame)
        self.assertEqual(len(full), 1)
        np.testing.assert_allclose(full[0]["bbox"], [0.0, 0.0, 200.0, 120.0])

        explicit = infer.boxes_for_frame(frame, explicit_bboxes=[[1, 2, 30, 40], [5, 6, 50, 60]])
        self.assertEqual(len(explicit), 2)
        np.testing.assert_allclose(explicit[1]["bbox"], [5.0, 6.0, 50.0, 60.0])

        detected = infer.boxes_for_frame(frame, detector=lambda img: [{"bbox": np.array([3, 4, 50, 60, 0.9])}])
        self.assertEqual(len(detected), 1)
        np.testing.assert_allclose(detected[0]["bbox"], [3.0, 4.0, 50.0, 60.0, 0.9])

    def test_image_read_write_roundtrip_and_serialization(self):
        image = np.full((32, 48, 3), 123, dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="nuwa_infer_io_") as tmp:
            path = Path(tmp) / "sample frame.png"
            infer.write_bgr_image(path, image)
            restored = infer.read_bgr_image(path)
            self.assertEqual(restored.shape, image.shape)
            np.testing.assert_array_equal(restored, image)

        serialized = infer.serialize_pose_results([
            {"bbox": np.array([1.0, 2.0, 30.0, 40.0]),
             "keypoints": np.array([[5.0, 6.0, 0.9], [7.0, 8.0, 0.8]])}
        ])
        self.assertEqual(len(serialized), 1)
        self.assertEqual(serialized[0]["bbox_xyxy"], [1.0, 2.0, 30.0, 40.0])
        self.assertEqual(len(serialized[0]["keypoints"]), 2)


if __name__ == "__main__":
    unittest.main()
