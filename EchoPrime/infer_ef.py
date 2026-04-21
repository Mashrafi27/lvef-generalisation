"""
EchoPrime zero-shot EF evaluation on:
  - EchoNet-Dynamic TEST set
  - EchoNet-Pediatric A4C fold-9 test set
  - CAMUS 4CH test set

EchoPrime uses retrieval-based EF prediction (kNN over candidate study embeddings).
Input: (N, 3, 16, 224, 224) — N videos per study, 16 frames sampled at stride 2.
Must be run from the EchoPrime repo root directory.
"""

import os
import sys
import argparse
import math
import numpy as np
import pandas as pd
import nibabel as nib
import cv2
import torch
from tqdm import tqdm

# Must run from EchoPrime root so relative paths in model.py work
ECHOPRIME_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(ECHOPRIME_DIR)
sys.path.insert(0, ECHOPRIME_DIR)

FRAMES_TO_TAKE = 32
FRAME_STRIDE   = 2   # → 16 actual frames fed to model
VIDEO_SIZE     = 224
MEAN = torch.tensor([29.110628, 28.076836, 29.096405]).reshape(3, 1, 1, 1)
STD  = torch.tensor([47.989223, 46.456997, 47.20083]).reshape(3, 1, 1, 1)


# ─── video loaders ────────────────────────────────────────────────────────────

def _preprocess_frames(frames_hwc: np.ndarray) -> torch.Tensor:
    """
    frames_hwc: (T, H, W, 3) uint8
    Returns: (3, 16, 224, 224) float tensor, normalised, stride-2 sampled
    """
    T = frames_hwc.shape[0]
    x = np.zeros((T, VIDEO_SIZE, VIDEO_SIZE, 3), dtype=np.float32)
    for i in range(T):
        frame = cv2.cvtColor(frames_hwc[i], cv2.COLOR_BGR2RGB)
        x[i] = _crop_and_scale(frame, res=(VIDEO_SIZE, VIDEO_SIZE), zoom=0.1)

    x = torch.as_tensor(x).permute(3, 0, 1, 2).float()  # (3, T, H, W)
    x.sub_(MEAN).div_(STD)

    # Pad if shorter than FRAMES_TO_TAKE
    if x.shape[1] < FRAMES_TO_TAKE:
        reps = math.ceil(FRAMES_TO_TAKE / x.shape[1])
        x = x.repeat(1, reps, 1, 1)

    # Sample 16 frames with stride 2
    x = x[:, 0:FRAMES_TO_TAKE:FRAME_STRIDE, :, :]   # (3, 16, 224, 224)
    return x


def _crop_and_scale(img, res=(224, 224), interpolation=cv2.INTER_CUBIC, zoom=0.1):
    in_res = (img.shape[1], img.shape[0])
    r_in  = in_res[0] / in_res[1]
    r_out = res[0]    / res[1]
    if r_in > r_out:
        padding = int(round((in_res[0] - r_out * in_res[1]) / 2))
        img = img[:, padding:-padding]
    if r_in < r_out:
        padding = int(round((in_res[1] - in_res[0] / r_out) / 2))
        img = img[padding:-padding]
    if zoom != 0:
        pad_x = round(int(img.shape[1] * zoom))
        pad_y = round(int(img.shape[0] * zoom))
        img = img[pad_y:-pad_y, pad_x:-pad_x]
    return cv2.resize(img, res, interpolation=interpolation)


def load_avi(path: str) -> torch.Tensor:
    """Load AVI → preprocessed (3, 16, 224, 224) tensor."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"Empty video: {path}")
    return _preprocess_frames(np.stack(frames))


def load_nifti(path: str) -> torch.Tensor:
    """Load CAMUS NIfTI → preprocessed (3, 16, 224, 224) tensor."""
    arr = nib.load(path).get_fdata()   # (H, W, T)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    T = arr.shape[2]
    frames = []
    for t in range(T):
        frame = arr[:, :, t]
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        frames.append(frame_bgr)
    return _preprocess_frames(np.stack(frames))


# ─── evaluation loop ──────────────────────────────────────────────────────────

def evaluate(ep, records, load_fn, device, desc=""):
    results = []
    for rec in tqdm(records, desc=desc):
        try:
            tensor = load_fn(rec['path']).unsqueeze(0)   # (1, 3, 16, 224, 224)
            tensor = tensor.to(device)
            encoded = ep.encode_study(tensor, visualize=False)
            metrics = ep.predict_metrics(encoded)
            pred_ef = float(metrics['ejection_fraction'])
        except Exception as e:
            print(f"  [skip] {rec['path']}: {e}")
            continue
        results.append({'GT_EF': rec['gt_ef'], 'Pred_EF': pred_ef, 'id': rec['id']})

    df = pd.DataFrame(results)
    if df.empty:
        print("ERROR: no predictions — all samples were skipped")
        return df, float('nan'), float('nan'), float('nan')
    gt   = df['GT_EF'].values
    pred = df['Pred_EF'].values
    mae  = np.abs(gt - pred).mean()
    rmse = np.sqrt(((gt - pred) ** 2).mean())
    r2   = 1 - ((gt - pred) ** 2).sum() / ((gt - gt.mean()) ** 2).sum()
    return df, mae, rmse, r2


def print_results(name, n, mae, rmse, r2):
    print(f"\n{'='*55}")
    print(f"  {name}  (n={n})")
    print(f"  Model: EchoPrime (zero-shot)")
    print(f"{'='*55}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"{'='*55}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                        choices=["dynamic", "pediatric", "camus"],
                        help="Which dataset to evaluate")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--out_csv", default=None)
    args = parser.parse_args()

    # EchoPrime hardcodes cuda:0 internally; use CUDA_VISIBLE_DEVICES to remap
    from echo_prime import EchoPrime
    print("[model] Loading EchoPrime...")
    ep = EchoPrime()
    device = ep.device  # always cuda:0 (or whatever EchoPrime chose)

    # ── EchoNet-Dynamic TEST ──────────────────────────────────────────────────
    if args.dataset == "dynamic":
        ROOT = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
        df   = pd.read_csv(os.path.join(ROOT, "FileList.csv"))
        df   = df[df["Split"] == "TEST"].reset_index(drop=True)
        records = [
            {'path': os.path.join(ROOT, "Videos", f"{row['FileName']}.avi"),
             'gt_ef': float(row['EF']), 'id': row['FileName']}
            for _, row in df.iterrows()
        ]
        out_csv = args.out_csv or os.path.join(ECHOPRIME_DIR, "echoprime_dynamic_ef.csv")
        res_df, mae, rmse, r2 = evaluate(ep, records, load_avi, device, "EchoNet-Dynamic")
        print_results("EchoNet-Dynamic TEST", len(res_df), mae, rmse, r2)

    # ── EchoNet-Pediatric A4C fold-9 test ────────────────────────────────────
    elif args.dataset == "pediatric":
        ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
        df   = pd.read_csv(os.path.join(ROOT, "FileList.csv"))
        df   = df[df["Split"] == 9].reset_index(drop=True)
        records = [
            {'path': os.path.join(ROOT, "Videos", row['FileName']),
             'gt_ef': float(row['EF']), 'id': row['FileName']}
            for _, row in df.iterrows()
        ]
        out_csv = args.out_csv or os.path.join(ECHOPRIME_DIR, "echoprime_pediatric_ef.csv")
        res_df, mae, rmse, r2 = evaluate(ep, records, load_avi, device, "EchoNet-Pediatric")
        print_results("EchoNet-Pediatric A4C (fold-9)", len(res_df), mae, rmse, r2)

    # ── CAMUS 4CH test ────────────────────────────────────────────────────────
    elif args.dataset == "camus":
        df = pd.read_csv("/data/ahmedaly/public/CAMUS_public/camus_split.csv")
        df = df[(df["split"] == "test") & (df["view"] == "4CH")].reset_index(drop=True)
        records = [
            {'path': row['path'], 'gt_ef': float(row['EF']), 'id': row['patient_id']}
            for _, row in df.iterrows()
        ]
        out_csv = args.out_csv or os.path.join(ECHOPRIME_DIR, "echoprime_camus_ef.csv")
        res_df, mae, rmse, r2 = evaluate(ep, records, load_nifti, device, "CAMUS 4CH")
        print_results("CAMUS 4CH test", len(res_df), mae, rmse, r2)

    res_df.to_csv(out_csv, index=False)
    print(f"[done] Predictions saved to: {out_csv}")


if __name__ == "__main__":
    main()
