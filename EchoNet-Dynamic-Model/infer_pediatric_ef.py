"""
Run EchoNet-Dynamic pretrained model (R(2+1)D-18) on EchoNet-Pediatric A4C
and evaluate EF prediction performance (OOD generalization).
"""

import os
import math
import argparse
import numpy as np
import pandas as pd
import cv2
import torch
import torchvision
from tqdm import tqdm

PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
DYNAMIC_ROOT   = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
WEIGHTS        = os.path.join(os.path.dirname(__file__), "weights", "r2plus1d_18_32_2_pretrained.pt")

# Mean/std computed from EchoNet-Dynamic training set (RGB order, [0-255] scale)
MEAN = np.array([33.93, 33.79, 33.74], dtype=np.float32)
STD  = np.array([50.61, 50.49, 50.42], dtype=np.float32)

FRAMES = 32
PERIOD = 2   # sample every 2nd frame


def loadvideo(path: str) -> np.ndarray:
    """Load video -> float32 array (3, T, H, W) in [0, 255]."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"Empty video: {path}")
    video = np.stack(frames, axis=0).astype(np.float32)  # (T, H, W, 3)
    video = video.transpose(3, 0, 1, 2)                  # (3, T, H, W)
    return video


def sample_clip(video: np.ndarray, frames: int = FRAMES, period: int = PERIOD) -> np.ndarray:
    """Sample a fixed-length clip (with wrapping if too short)."""
    c, t, h, w = video.shape
    needed = frames * period
    if t < needed:
        # Tile video until long enough
        reps = math.ceil(needed / t)
        video = np.concatenate([video] * reps, axis=1)
    start = 0  # deterministic: take from the beginning (matches test-time in echonet)
    idx = start + np.arange(frames) * period
    return video[:, idx, :, :]   # (3, frames, H, W)


def preprocess(clip: np.ndarray) -> torch.Tensor:
    """Normalize and convert to tensor (3, F, H, W)."""
    clip = clip.astype(np.float32)
    clip -= MEAN.reshape(3, 1, 1, 1)
    clip /= STD.reshape(3, 1, 1, 1)
    return torch.from_numpy(clip)


def predict_all_clips(video: np.ndarray, model: torch.nn.Module,
                      device: torch.device, frames: int = FRAMES,
                      period: int = PERIOD) -> float:
    """Average predictions over all possible clips (as in echonet test-time eval)."""
    c, t, h, w = video.shape
    needed = frames * period
    if t < needed:
        reps = math.ceil(needed / t)
        video = np.concatenate([video] * reps, axis=1)
        t = video.shape[1]

    starts = np.arange(t - (frames - 1) * period)
    clips = []
    for s in starts:
        idx = s + np.arange(frames) * period
        clips.append(video[:, idx, :, :])

    preds = []
    batch_size = 16
    for i in range(0, len(clips), batch_size):
        batch = torch.stack([preprocess(c) for c in clips[i:i+batch_size]], dim=0).to(device)
        with torch.inference_mode():
            out = model(batch).squeeze(1).cpu().numpy()
        preds.extend(out.tolist())
    return float(np.mean(preds))


def build_model(weights_path: str, device: torch.device) -> torch.nn.Module:
    model = torchvision.models.video.r2plus1d_18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    # Checkpoint may have DataParallel prefix
    state = ckpt["state_dict"]
    if all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"[model] Loaded epoch={ckpt.get('epoch','?')}, loss={ckpt.get('loss', float('nan')):.4f}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",    default=WEIGHTS)
    parser.add_argument("--gpu",        type=int, default=1)
    parser.add_argument("--all_clips",  action="store_true",
                        help="Average over all clips (slower but matches echonet eval)")
    parser.add_argument("--out_csv",    default=
        "/home/ahmedaly/Mashrafi/EchoNet-Dynamic-Model/pediatric_ef_predictions.csv")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = build_model(args.weights, device)

    filelist = os.path.join(PEDIATRIC_ROOT, "FileList.csv")
    df = pd.read_csv(filelist)
    # Use fold 0 test split (or all if no split column matches)
    if "Split" in df.columns:
        test_df = df[df["Split"] == 9].reset_index(drop=True)  # fold 9 = test
    else:
        test_df = df.reset_index(drop=True)
    print(f"[data] EchoNet-Pediatric A4C: {len(test_df)} videos")

    results = []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
        vpath = os.path.join(PEDIATRIC_ROOT, "Videos", row["FileName"])
        try:
            video = loadvideo(vpath)
            if args.all_clips:
                pred = predict_all_clips(video, model, device)
            else:
                clip = sample_clip(video)
                tensor = preprocess(clip).unsqueeze(0).to(device)
                with torch.inference_mode():
                    pred = model(tensor).item()
            results.append({"FileName": row["FileName"], "GT_EF": float(row["EF"]), "Pred_EF": pred})
        except Exception as e:
            print(f"  [skip] {row['FileName']}: {e}")

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.out_csv, index=False)

    gt   = out_df["GT_EF"].values
    pred = out_df["Pred_EF"].values
    mae  = np.abs(gt - pred).mean()
    rmse = np.sqrt(((gt - pred) ** 2).mean())
    ss_res = ((gt - pred) ** 2).sum()
    ss_tot = ((gt - gt.mean()) ** 2).sum()
    r2   = 1 - ss_res / ss_tot

    print(f"\n{'='*55}")
    print(f"  EchoNet-Pediatric A4C  OOD  (n={len(out_df)})")
    print(f"  Model: EchoNet-Dynamic R(2+1)D-18")
    print(f"{'='*55}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"{'='*55}")
    print(f"\n[done] Predictions saved to: {args.out_csv}")


if __name__ == "__main__":
    main()
