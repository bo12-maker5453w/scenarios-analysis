import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WALE_NET_ROOT = PROJECT_ROOT / "wale_net"
if str(WALE_NET_ROOT) not in sys.path:
    sys.path.insert(0, str(WALE_NET_ROOT))

from mod_prediction.utils.dataset import CRDataset  # noqa: E402
from mod_prediction.utils.model import predictionNet  # noqa: E402
RS_IMG = 4
POINT_ZERO = 128
PIXEL_PER_METER = 1


def to_pixel(point):
    return (
        int((point[0] * PIXEL_PER_METER + POINT_ZERO) * RS_IMG),
        int((-point[1] * PIXEL_PER_METER + POINT_ZERO) * RS_IMG),
    )


def to_crop_pixel(point, crop_box, output_size):
    px, py = to_pixel(point)
    left, top, right, bottom = crop_box
    scale_x = output_size[0] / max(1, right - left)
    scale_y = output_size[1] / max(1, bottom - top)
    return int((px - left) * scale_x), int((py - top) * scale_y)


def compute_crop_box(gt, pred, image_shape, crop_size):
    points = np.vstack([gt[:, :2], pred[:, :2]])
    pixels = np.asarray([to_pixel(point) for point in points], dtype=float)
    height, width = image_shape[:2]
    crop_size = int(min(max(crop_size, 260), min(width, height)))

    center = pixels.mean(axis=0)
    min_xy = pixels.min(axis=0)
    max_xy = pixels.max(axis=0)
    span = max(float(np.max(max_xy - min_xy)), 1.0)
    size = int(max(crop_size, span * 1.55))
    size = min(size, min(width, height))

    left = int(round(center[0] - size / 2))
    top = int(round(center[1] - size / 2))
    left = max(0, min(left, width - size))
    top = max(0, min(top, height - size))
    return left, top, left + size, top + size


def draw_points_alpha(img, points, color, radius, alpha, crop_box=None, output_size=None, draw_line=True):
    overlay = img.copy()
    pixel_points = []
    for point in points:
        if crop_box is None:
            pixel = to_pixel(point)
        else:
            pixel = to_crop_pixel(point, crop_box, output_size)
        pixel_points.append(pixel)
    if draw_line and len(pixel_points) >= 2:
        cv2.polylines(overlay, [np.asarray(pixel_points, dtype=np.int32)], False, color, max(2, radius - 1))
    for pixel in pixel_points:
        cv2.circle(overlay, pixel, radius, color, -1)
    return cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0)


def draw_local_prediction(fut_gt, fut_pred, sc_img, sample_id, ade, fde, crop_size):
    np_sc_img = cv2.cvtColor(
        np.array(sc_img / 255).reshape(256, 256, 1).astype(np.float32),
        cv2.COLOR_GRAY2BGR,
    )
    np_sc_img = cv2.resize(np_sc_img, (np_sc_img.shape[0] * RS_IMG, np_sc_img.shape[1] * RS_IMG))
    np_sc_img = cv2.flip(np_sc_img, 1)

    fut_pred = np.asarray(fut_pred, dtype=float)
    fut_gt = np.asarray(fut_gt, dtype=float)

    crop_box = compute_crop_box(fut_gt, fut_pred, np_sc_img.shape, crop_size)
    left, top, right, bottom = crop_box
    np_sc_img = np_sc_img[top:bottom, left:right]
    np_sc_img = cv2.resize(np_sc_img, (256 * RS_IMG, 256 * RS_IMG), interpolation=cv2.INTER_LINEAR)
    output_size = (np_sc_img.shape[1], np_sc_img.shape[0])

    # Prediction first: thinner and more transparent, so overlapped GT remains readable.
    np_sc_img = draw_points_alpha(
        np_sc_img,
        fut_pred[:, :2],
        (0, 0, 1),
        radius=5,
        alpha=0.78,
        crop_box=crop_box,
        output_size=output_size,
    )
    np_sc_img = draw_points_alpha(
        np_sc_img,
        fut_gt[:, :2],
        (0, 1, 0),
        radius=5,
        alpha=0.70,
        crop_box=crop_box,
        output_size=output_size,
    )

    cv2.putText(np_sc_img, "GT", (45, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 1, 0), 4)
    cv2.putText(np_sc_img, "Pred", (45, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 1), 4)
    cv2.putText(np_sc_img, sample_id, (45, 865), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (1, 1, 1), 3)
    cv2.putText(
        np_sc_img,
        f"ADE={ade:.2f}m   FDE={fde:.2f}m",
        (45, 920),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (1, 1, 1),
        4,
    )
    return (np.clip(np_sc_img, 0, 1) * 255).astype(np.uint8)


def load_model(config_path, model_path, out_length):
    with open(config_path, "r", encoding="utf-8") as file:
        args = json.load(file)
    args["use_cuda"] = False
    args["debug"] = False
    args["online_layer"] = 0
    args["out_length"] = int(out_length)
    net = predictionNet(args)
    net.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    net.eval()
    return net


def predict_one(net, dataset, idx, out_length):
    sample = dataset[idx]
    sample_id, hist, fut, _, sc_img = sample
    _, hist_batch, nbrs_batch, fut_batch, sc_img_batch = dataset.collate_fn([sample])
    fut_batch = fut_batch[:out_length, :, :]
    with torch.no_grad():
        fut_pred = net(hist_batch, nbrs_batch, sc_img_batch)
    pred = np.asarray(fut_pred[:out_length, 0, :2].detach().cpu().tolist(), dtype=float)
    gt = np.asarray(fut_batch[:, 0, :].detach().cpu().tolist(), dtype=float)
    errors = np.linalg.norm(pred - gt, axis=1)
    return sample_id, gt, pred, sc_img, float(np.mean(errors)), float(errors[-1])


def make_panel(img):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return pil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260505)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--out-length", type=int, default=20)
    parser.add_argument("--max-fde", type=float, default=8.0)
    parser.add_argument("--crop-size", type=int, default=430)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=WALE_NET_ROOT / "data" / "random_test_50_3" / "test.txt",
    )
    parser.add_argument(
        "--img-path",
        type=Path,
        default=WALE_NET_ROOT / "data" / "sc_imgs_random_test_50_3",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "outputs"
        / "figures"
        / "prediction_random_test_50_3"
        / "prediction_case_4panel_random_pred_thin.png",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    dataset = CRDataset(str(args.dataset), img_path=str(args.img_path))
    net = load_model(
        WALE_NET_ROOT / "mod_prediction" / "configs" / "best_config.json",
        WALE_NET_ROOT / "mod_prediction" / "trained_models" / "best_model.tar",
        args.out_length,
    )

    indices = list(range(len(dataset)))
    random.shuffle(indices)
    selected = []
    for idx in indices:
        sample_id, gt, pred, sc_img, ade, fde = predict_one(net, dataset, idx, args.out_length)
        if np.isfinite(ade) and np.isfinite(fde) and fde <= args.max_fde:
            selected.append((sample_id, gt, pred, sc_img, ade, fde))
        if len(selected) >= args.count:
            break

    if len(selected) < args.count:
        raise RuntimeError(f"Only selected {len(selected)} valid cases.")

    panels = [
        make_panel(draw_local_prediction(*case[1:4], case[0], case[4], case[5], args.crop_size))
        for case in selected
    ]
    w, h = panels[0].size
    gap = 24
    canvas = Image.new("RGB", (2 * w + gap, 2 * h + gap), (255, 255, 255))
    for panel, pos in zip(panels, [(0, 0), (w + gap, 0), (0, h + gap), (w + gap, h + gap)]):
        canvas.paste(panel, pos)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, quality=95)
    sidecar = args.output.with_suffix(".txt")
    with sidecar.open("w", encoding="utf-8") as file:
        for i, (sample_id, _, _, _, ade, fde) in enumerate(selected, start=1):
            file.write(f"{i}: {sample_id} ADE={ade:.3f} FDE={fde:.3f}\n")
    print(args.output)
    print(sidecar)


if __name__ == "__main__":
    main()
