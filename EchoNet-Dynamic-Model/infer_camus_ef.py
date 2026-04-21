"""
Run EchoNet-Dynamic pretrained R(2+1)D-18 on CAMUS 4CH test set (OOD evaluation).
CAMUS videos are stored as NIfTI half-sequences (~18 frames).
"""

import os
import math
import numpy as np
import pandas as pd
import nibabel as nib
import cv2
import torch
import torchvision
from tqdm import tqdm

CAMUS_CSV  = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
WEIGHTS    = os.path.join(os.path.dirname(__file__), "weights", "r2plus1d_18_32_2_pretrained.pt")

MEAN   = np.array([33.93, 33.79, 33.74], dtype=np.float32)
STD    = np.array([50.61, 50.49, 50.42], dtype=np.float32)
FRAMES = 32
PERIOD = 2
RESIZE = 112  # EchoNet-Dynamic native resolution


def load_camus_video(nifti_path: str) -> np.ndarray:
    """Load CAMUS NIfTI → float32 (3, T, H, W) in [0, 255] resized to RESIZE x RESIZE."""
    img = nib.load(nifti_path)
    arr = img.get_fdata()          # (H, W, T), float64, [0, 255]
    arr = np.clip(arr, 0, 255).astype(np.float32)

    T = arr.shape[2]
    frames = []
    for t in range(T):
        frame = arr[:, :, t]       # (H, W)
        frame = cv2.resize(frame, (RESIZE, RESIZE), interpolation=cv2.INTER_AREA)
        frame_rgb = np.stack([frame, frame, frame], axis=-1)  # (H, W, 3)
        frames.append(frame_rgb)

    video = np.stack(frames, axis=0)          # (T, H, W, 3)
    video = video.transpose(3, 0, 1, 2)       # (3, T, H, W)
    return video


def predict_all_clips(video: np.ndarray, model: torch.nn.Module,
                      device: torch.device) -> float:
    """Average predictions over all possible clips (period=2, 32 frames each)."""
    c, t, h, w = video.shape
    needed = FRAMES * PERIOD
    if t < needed:
        reps = math.ceil(needed / t)
        video = np.tile(video, (1, reps, 1, 1))
        t = video.shape[1]

    starts = np.arange(t - (FRAMES - 1) * PERIOD)
    clips  = [video[:, s + np.arange(FRAMES) * PERIOD, :, :] for s in starts]

    preds = []
    batch_size = 16
    for i in range(0, len(clips), batch_size):
        batch_np = np.stack(clips[i:i + batch_size], axis=0).astype(np.float32)
        batch_np -= MEAN.reshape(1, 3, 1, 1, 1)
        batch_np /= STD.reshape(1, 3, 1, 1, 1)
        batch = torch.from_numpy(batch_np).to(device)
        with torch.inference_mode():
            out = model(batch).squeeze(1).cpu().numpy()
        preds.extend(out.tolist())
    return float(np.mean(preds))


def build_model(weights_path: str, device: torch.device) -> torch.nn.Module:
    model = torchvision.models.video.r2plus1d_18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    if all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"[model] Loaded epoch={ckpt.get('epoch','?')}")
    return model


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",     type=int, default=1)
    parser.add_argument("--view",    default="4CH", choices=["4CH", "2CH", "both"])
    parser.add_argument("--out_csv", default="/home/ahmedaly/Mashrafi/EchoNet-Dynamic-Model/camus_ef_predictions.csv")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model  = build_model(WEIGHTS, device)

    df = pd.read_csv(CAMUS_CSV)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if args.view != "both":
        test_df = test_df[test_df["view"] == args.view].reset_index(drop=True)
    print(f"[data] CAMUS {args.view} test set: {len(test_df)} samples")

    results = []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
        try:
            video = load_camus_video(row["path"])
            pred  = predict_all_clips(video, model, device)
            results.append({
                "patient_id": row["patient_id"],
                "view":       row["view"],
                "GT_EF":      float(row["EF"]),
                "Pred_EF":    pred,
            })
        except Exception as e:
            print(f"  [skip] {row['patient_id']}: {e}")

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.out_csv, index=False)

    gt   = out_df["GT_EF"].values
    pred = out_df["Pred_EF"].values
    mae  = np.abs(gt - pred).mean()
    rmse = np.sqrt(((gt - pred) ** 2).mean())
    r2   = 1 - ((gt - pred) ** 2).sum() / ((gt - gt.mean()) ** 2).sum()

    print(f"\n{'='*55}")
    print(f"  CAMUS {args.view} OOD (n={len(out_df)})")
    print(f"  Model: EchoNet-Dynamic R(2+1)D-18")
    print(f"{'='*55}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"{'='*55}")
    print(f"[done] Predictions saved to: {args.out_csv}")


if __name__ == "__main__":
    main()
