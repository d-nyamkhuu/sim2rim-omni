"""Standalone unit tests for the DINOv3 57-keypoint court detection & 3D calibration pipeline.

Pure NumPy/OpenCV/SciPy tests run offline in CPU environments without requiring ``sim2rim``.
PyTorch / Transformers tests run automatically whenever those packages are installed.
"""
from __future__ import annotations

import json
import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

_UP = np.array([0.0, 0.0, 1.0])


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _look_rotation(pos: np.ndarray, target: np.ndarray, roll: float = 0.0):
    f = _unit(np.asarray(target, float) - np.asarray(pos, float))
    r = np.cross(f, _UP)
    r = _unit(np.array([1.0, 0.0, 0.0]) if np.linalg.norm(r) < 1e-6 else r)
    u = np.cross(r, f)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        r, u = c * r + s * u, -s * r + c * u
    return r, u, f


def _opencv_extrinsics(pos: np.ndarray, r: np.ndarray, u: np.ndarray, f: np.ndarray):
    R = np.stack([r, -u, f], axis=0)
    return R, -R @ np.asarray(pos, float)


def _intrinsics(f_mm: float, sensor_w_mm: float, width: int, height: int) -> np.ndarray:
    fx = f_mm / sensor_w_mm * width
    return np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])


def _project(K: np.ndarray, R: np.ndarray, t: np.ndarray, X: np.ndarray):
    Xc = np.atleast_2d(X) @ R.T + t
    z = Xc[:, 2:3]
    uv = (Xc[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)) @ K[:2, :2].T + K[:2, 2]
    return uv, z[:, 0]


def _floor_homography(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    Hm = K @ np.stack([R[:, 0], R[:, 1], t], axis=1)
    return Hm / Hm[2, 2] if abs(Hm[2, 2]) > 1e-6 else Hm / np.linalg.norm(Hm)


def _write_synthetic_court_clip(clip_dir: Path, *, seed: int, cam_pos: np.ndarray, n_frames: int = 3) -> None:
    from PIL import Image

    from court_kp.schema import court_world_xyz

    W, H = 640, 360
    K = _intrinsics(38.0, 36.0, W, H)
    R, t = _opencv_extrinsics(cam_pos, *_look_rotation(cam_pos, np.array([0.0, 0.0, 0.8])))
    Hm = _floor_homography(K, R, t)
    uv, z = _project(K, R, t, court_world_xyz("nba"))
    vis = np.where((z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H), 2, 0)

    (clip_dir / "frames").mkdir(parents=True, exist_ok=True)
    (clip_dir / "labels").mkdir(parents=True, exist_ok=True)
    scene = {"seed": seed, "width": W, "height": H, "fps": 6, "n_frames": n_frames, "court": {"name": "nba"}}
    (clip_dir / "scene.json").write_text(json.dumps(scene))
    (clip_dir / "labels" / "clip.json").write_text(json.dumps(scene))

    img = Image.fromarray(np.full((H, W, 3), 120, dtype=np.uint8))
    records: list[str] = []
    for idx in range(n_frames):
        rel = f"frames/rgb_{idx + 1:04d}.jpg"
        img.save(clip_dir / rel)
        rec = {
            "frame": idx,
            "image": rel,
            "court_kp_extended": {
                "xy": [round(float(v), 4) for v in uv.ravel()],
                "vis": [int(v) for v in vis],
            },
            "camera": {
                "position": [float(v) for v in cam_pos],
                "R": [float(v) for v in R.ravel()],
                "H_floor_to_image": [float(v) for v in Hm.ravel()],
            },
        }
        records.append(json.dumps(rec))
    (clip_dir / "labels" / "master.jsonl").write_text("\n".join(records) + "\n")


class CourtSchemaAndCalibrationTest(unittest.TestCase):
    def test_schema_geometry_and_involutions_all_leagues(self):
        from court_kp.schema import (
            EXT57_HFLIP,
            EXT57_NAMES,
            EXT57_ROT180,
            FLOOR_INDICES,
            HOOP_INDICES,
            SUPPORTED_LEAGUES,
            court_world_xyz,
            ext57_to_roboflow33,
        )

        self.assertEqual(len(EXT57_NAMES), 57)
        self.assertEqual(len(FLOOR_INDICES) + len(HOOP_INDICES), 57)
        sim_courts = None
        sim_rf_flip = None
        try:
            from sim2rim.core.court import COURTS as sim_courts
            from sim2rim.core.court import ROBOFLOW33_FLIP as sim_rf_flip
        except ImportError:
            pass

        for league in SUPPORTED_LEAGUES:
            ours_xyz = court_world_xyz(league)
            self.assertEqual(ours_xyz.shape, (57, 3))
            if sim_courts is not None and league in sim_courts:
                sim_ext = sim_courts[league].keypoints()
                self.assertEqual([n for n, _ in sim_ext], list(EXT57_NAMES))
                sim_xyz = np.stack([p for _, p in sim_ext], axis=0)
                np.testing.assert_allclose(ours_xyz, sim_xyz, atol=1e-6)

            rf_ours = ext57_to_roboflow33(ours_xyz)
            self.assertEqual(rf_ours.shape, (33, 3))
            self.assertGreater(rf_ours[0, 1], 0.0)
            self.assertLess(rf_ours[5, 1], 0.0)
            self.assertGreater(rf_ours[27, 1], 0.0)
            self.assertLess(rf_ours[32, 1], 0.0)

            hflip_xyz = ours_xyz[list(EXT57_HFLIP)]
            np.testing.assert_allclose(hflip_xyz[:, 0], -ours_xyz[:, 0], atol=1e-6)
            np.testing.assert_allclose(hflip_xyz[:, 1], ours_xyz[:, 1], atol=1e-6)
            np.testing.assert_allclose(hflip_xyz[:, 2], ours_xyz[:, 2], atol=1e-6)

            if sim_rf_flip is not None:
                rf_hflip = ext57_to_roboflow33(hflip_xyz)
                np.testing.assert_allclose(rf_hflip, rf_ours[sim_rf_flip], atol=1e-6)

            rot_xyz = ours_xyz[list(EXT57_ROT180)]
            np.testing.assert_allclose(rot_xyz[:, 0], -ours_xyz[:, 0], atol=1e-6)
            np.testing.assert_allclose(rot_xyz[:, 1], -ours_xyz[:, 1], atol=1e-6)
            np.testing.assert_allclose(rot_xyz[:, 2], ours_xyz[:, 2], atol=1e-6)
            np.testing.assert_array_equal(np.asarray(EXT57_ROT180)[list(EXT57_ROT180)], np.arange(57))
            np.testing.assert_array_equal(np.asarray(EXT57_HFLIP)[list(EXT57_HFLIP)], np.arange(57))

    @unittest.skipUnless(all(find_spec(m) for m in ("cv2", "scipy")), "requires opencv and scipy")
    def test_3d_pnp_and_homography_recovery_with_noise(self):
        from court_kp.calibration import (
            auto_select_league,
            evaluate_homography_iou,
            solve_camera_3d,
            solve_homography,
        )
        from court_kp.schema import court_world_xyz

        W, H = 1280, 720
        K_gt = _intrinsics(42.0, 36.0, W, H)
        pos_gt = np.array([-2.0, -18.5, 8.2])
        r, u, f = _look_rotation(pos_gt, np.array([-6.0, 0.0, 1.0]))
        R_gt, t_gt = _opencv_extrinsics(pos_gt, r, u, f)
        H_gt = _floor_homography(K_gt, R_gt, t_gt)

        xyz = court_world_xyz("nba")
        uv, z = _project(K_gt, R_gt, t_gt, xyz)
        in_frame = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)

        rng = np.random.default_rng(7)
        noisy_uv = uv + rng.normal(0.0, 1.2, size=uv.shape)
        in_idx = np.where(in_frame)[0]
        noisy_uv[in_idx[0]] += np.array([120.0, -90.0])
        noisy_uv[in_idx[1]] += np.array([-140.0, 85.0])
        conf = np.where(in_frame, 0.92, 0.02)

        h_res = solve_homography(noisy_uv, conf, league="nba", min_conf=0.35)
        self.assertTrue(h_res.ok)
        hm = evaluate_homography_iou(h_res.H_floor_to_image, H_gt, league="nba", image_size=(W, H))
        self.assertGreater(hm["iou_part"], 0.96)
        self.assertGreater(hm["iou_whole"], 0.94)

        cal = solve_camera_3d(noisy_uv, conf, (W, H), league="nba", min_conf=0.35)
        self.assertTrue(cal.ok)
        self.assertEqual(cal.mode, "pnp_3d")
        self.assertGreater(cal.n_hoop_inliers, 0)
        self.assertLess(cal.reproj_error_px, 3.0)
        self.assertLess(abs(cal.K[0, 0] - K_gt[0, 0]) / K_gt[0, 0], 0.06)
        self.assertLess(float(np.linalg.norm(cal.camera_position - pos_gt)), 0.8)

        auto_res = auto_select_league(uv, conf, (W, H), leagues=("nba", "fiba"))
        self.assertTrue(auto_res.ok)
        self.assertEqual(auto_res.league, "nba")

    @unittest.skipUnless(all(find_spec(m) for m in ("cv2", "PIL", "scipy")), "requires opencv, pillow, scipy")
    def test_dataset_discovery_canonicalizes_broadcast_opposite(self):
        from court_kp.calibration import evaluate_homography_iou, solve_homography
        from court_kp.dataset import _apply_affine, _apply_hflip, _apply_photometric_sim2real, discover_court_samples

        with TemporaryDirectory() as directory:
            root = Path(directory)
            _write_synthetic_court_clip(
                root / "clips" / "train" / "main", seed=11, cam_pos=np.array([0.0, -19.0, 8.2])
            )
            _write_synthetic_court_clip(
                root / "clips" / "train" / "opp", seed=12, cam_pos=np.array([0.0, 19.0, 8.2])
            )

            cache = root / "cache" / "train.npz"
            samples = discover_court_samples(root, "train", canonicalize=True, cache_path=cache)
            self.assertEqual(len(samples), 6)
            self.assertTrue(cache.is_file())
            reloaded = discover_court_samples(root, "train", canonicalize=True, cache_path=cache)
            self.assertEqual(len(reloaded), 6)

            by_clip = {Path(s.image_path).parent.parent.name: s for s in samples}
            self.assertFalse(by_clip["main"].rotated_180)
            self.assertTrue(by_clip["opp"].rotated_180)

            s_opp = by_clip["opp"]
            h_res = solve_homography(s_opp.xy, (s_opp.vis > 0).astype(float), league=s_opp.league)
            self.assertTrue(h_res.ok)
            hm = evaluate_homography_iou(
                h_res.H_floor_to_image, s_opp.H_gt, league=s_opp.league, image_size=(s_opp.width, s_opp.height)
            )
            self.assertGreater(hm["iou_part"], 0.99)

            arr = np.full((s_opp.height, s_opp.width, 3), 140, dtype=np.uint8)
            rng = np.random.default_rng(0)
            f_im, f_xy, f_vis = _apply_hflip(arr, s_opp.xy, s_opp.vis)
            self.assertEqual(f_xy.shape, (57, 2))
            w_im, w_xy, w_vis = _apply_affine(f_im, f_xy, f_vis, 640, 384, rng, augment=True)
            self.assertEqual(w_im.shape, (384, 640, 3))
            p_im, p_vis = _apply_photometric_sim2real(w_im, w_xy, w_vis, rng)
            self.assertEqual(p_im.shape, (384, 640, 3))
            self.assertEqual(p_vis.shape, (57,))

    @unittest.skipUnless(all(find_spec(m) for m in ("cv2", "PIL", "scipy")), "requires opencv, pillow, scipy")
    def test_real_eval_roboflow33_yolo_and_coco(self):
        from PIL import Image

        from court_kp.eval_real import evaluate_roboflow33_items, load_roboflow33_coco, load_roboflow33_yolo
        from court_kp.schema import court_world_xyz, ext57_to_roboflow33

        W, H = 640, 360
        K = _intrinsics(38.0, 36.0, W, H)
        pos = np.array([0.0, -19.0, 8.5])
        R, t = _opencv_extrinsics(pos, *_look_rotation(pos, np.array([0.0, 0.0, 0.0])))
        uv57, z57 = _project(K, R, t, court_world_xyz("nba"))
        vis57 = np.where((z57 > 0.5) & (uv57[:, 0] >= 0) & (uv57[:, 0] < W) & (uv57[:, 1] >= 0) & (uv57[:, 1] < H), 2, 0)
        uv33 = ext57_to_roboflow33(uv57)
        vis33 = ext57_to_roboflow33(vis57)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            Image.fromarray(np.zeros((H, W, 3), dtype=np.uint8)).save(root / "images/frame0.jpg")

            parts = ["0", "0.5", "0.5", "1.0", "1.0"]
            for (x, y), v in zip(uv33, vis33):
                parts.extend([f"{x / W:.6f}", f"{y / H:.6f}", str(int(v))])
            (root / "labels/frame0.txt").write_text(" ".join(parts) + "\n")

            coco = {
                "images": [{"id": 1, "file_name": "frame0.jpg", "width": W, "height": H}],
                "annotations": [{
                    "id": 1, "image_id": 1, "category_id": 1,
                    "keypoints": [float(v) for (x, y), vis in zip(uv33, vis33) for v in (x, y, vis)],
                }],
            }
            (root / "coco.json").write_text(json.dumps(coco))

            yolo_items = load_roboflow33_yolo(root / "images", root / "labels")
            coco_items = load_roboflow33_coco(root / "images", root / "coco.json")
            self.assertEqual(len(yolo_items), 1)
            self.assertEqual(len(coco_items), 1)

            def perfect_pred(_rgb):
                return uv57.copy(), (vis57 > 0).astype(np.float64)

            for items in (yolo_items, coco_items):
                rep = evaluate_roboflow33_items(items, perfect_pred, league="nba")
                self.assertEqual(rep["n_images"], 1)
                self.assertAlmostEqual(rep["pck@5px"], 1.0, places=4)
                self.assertGreater(rep["iou_part"], 0.99)

    @unittest.skipUnless(all(find_spec(m) for m in ("cv2", "scipy")), "requires opencv and scipy")
    def test_viz3d_smoothing_height_and_mosaic_geometry(self):
        from court_kp.calibration import CalibrationResult
        from court_kp.viz3d import (
            _estimate_height_m,
            _unproject_to_floor,
            _world_to_mosaic_matrix,
            smooth_calibrations,
        )

        W, H = 1280, 720
        K = _intrinsics(40.0, 36.0, W, H)
        pos = np.array([0.0, -18.0, 8.0])
        R, t = _opencv_extrinsics(pos, *_look_rotation(pos, np.array([0.0, 0.0, 0.0])))
        Hm = _floor_homography(K, R, t)

        foot_world = np.array([[4.0, -2.0, 0.0], [4.0, -2.0, 2.05]])
        uv, _ = _project(K, R, t, foot_world)
        xy_rec = _unproject_to_floor(Hm, uv[0])
        np.testing.assert_allclose(xy_rec, [4.0, -2.0], atol=1e-4)
        h_rec = _estimate_height_m(K, R, t, xy_rec, float(uv[1, 1]))
        self.assertAlmostEqual(h_rec, 2.05, places=2)

        c0 = CalibrationResult(True, "nba", K, R, t, np.zeros(5), Hm, pos, 1.0, 20, 4, "pnp_3d")
        pos_j = pos + np.array([0.3, 0.0, 0.0])
        c1 = CalibrationResult(True, "nba", K, R, -R @ pos_j, np.zeros(5), _floor_homography(K, R, -R @ pos_j), pos_j, 1.0, 20, 4, "pnp_3d")
        pos_cut = pos + np.array([10.0, 0.0, 0.0])
        c2 = CalibrationResult(True, "nba", K, R, -R @ pos_cut, np.zeros(5), _floor_homography(K, R, -R @ pos_cut), pos_cut, 1.0, 20, 4, "pnp_3d")
        sm = smooth_calibrations([c0, c1, c2], alpha=0.5)
        self.assertEqual(len(sm), 3)
        np.testing.assert_allclose(sm[2].camera_position, pos_cut, atol=1e-6)

        M, mw, mh = _world_to_mosaic_matrix("nba", ppm=50.0, pad_m=1.5)
        center_px = M @ np.array([0.0, 0.0, 1.0])
        self.assertAlmostEqual(center_px[0], mw / 2.0, delta=1.0)
        self.assertAlmostEqual(center_px[1], mh / 2.0, delta=1.0)

    @unittest.skipUnless(all(find_spec(m) for m in ("torch", "transformers")), "requires torch and transformers")
    def test_hf_model_forward_loss_and_save_reload(self):
        import torch
        from transformers import AutoModel, ConvNextConfig, ViTConfig

        from court_kp.hf_model import DINOv3CourtConfig, DINOv3CourtKeypointModel
        from court_kp.train import compute_court_loss, save_hf_checkpoint

        for bcfg in (
            ConvNextConfig(num_channels=3, hidden_sizes=[16, 32, 64, 128], depths=[1, 1, 1, 1]),
            ViTConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64, patch_size=16, image_size=64),
        ):
            cfg = DINOv3CourtConfig(
                backbone_config=bcfg.to_dict(),
                num_keypoints=57,
                decoder_dim=32,
                input_width=64,
                input_height=64,
            )
            model = DINOv3CourtKeypointModel(cfg)
            x = torch.randn(2, 3, 64, 64)
            out = model(pixel_values=x)
            self.assertEqual(out.coords.shape, (2, 57, 2))
            self.assertEqual(out.scores.shape, (2, 57))
            self.assertEqual(out.heatmaps.shape, (2, 57, 16, 16))

            gt_coords = torch.rand(2, 57, 2)
            gt_vis = torch.randint(0, 3, (2, 57))
            loss, stats = compute_court_loss(out, gt_coords, gt_vis)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertIn("loss_hm", stats)

            with TemporaryDirectory() as directory:
                save_hf_checkpoint(model, Path(directory))
                reloaded = AutoModel.from_pretrained(directory, trust_remote_code=True).eval()
                with torch.no_grad():
                    out2 = reloaded(pixel_values=x)
                torch.testing.assert_close(out2.coords, model.eval()(pixel_values=x).coords, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
