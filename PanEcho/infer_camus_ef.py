"""
Run PanEcho (zero-shot) on CAMUS 4CH test set (OOD evaluation).
CAMUS videos stored as NIfTI half-sequences (~18 frames).
"""

import os
import sys
import numpy as np
import pandas as pd
import nibabel as nib
import cv2
import torch
from torchvision.transforms import v2
from torchvision import tv_tensors
from tqdm import tqdm

CAMUS_CSV  = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
PANECHO_DIR = os.path.dirname(os.path.abspath(__file__))

CLIP_LEN   = 16
NUM_CLIPS  = 4   # average over multiple random clips (matches PanEcho eval protocol)
MEAN_IN    = [0.485, 0.456, 0.406]
STD_IN     = [0.229, 0.224, 0.225]


def load_camus_frames(nifti_path: str) -> np.ndarray:
    """Load CAMUS NIfTI → uint8 array (T, H, W, 3) resized to 256x256."""
    img = nib.load(nifti_path)
    arr = img.get_fdata()           # (H, W, T), float64, [0, 255]
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    T   = arr.shape[2]
    frames = []
    for t in range(T):
        frame = arr[:, :, t]        # (H, W) grayscale
        frame = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
        frame_rgb = np.stack([frame, frame, frame], axis=-1)  # (H, W, 3)
        frames.append(frame_rgb)
    return np.stack(frames, axis=0)  # (T, 256, 256, 3)


def sample_clip(frames: np.ndarray, clip_len: int = CLIP_LEN) -> torch.Tensor:
    """Sample a random clip of clip_len frames (with tiling if too short)."""
    T = frames.shape[0]
    if T < clip_len:
        reps = -(-clip_len // T)
        frames = np.tile(frames, (reps, 1, 1, 1))
        T = frames.shape[0]
    start = np.random.randint(0, T - clip_len + 1)
    clip  = frames[start:start + clip_len]          # (clip_len, H, W, 3)
    v = tv_tensors.Video(clip.transpose(0, 3, 1, 2))  # (clip_len, 3, H, W)
    transform = v2.Compose([
        v2.CenterCrop(224),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=MEAN_IN, std=STD_IN),
    ])
    v = transform(v)                                # (clip_len, 3, 224, 224)
    v = v.permute(1, 0, 2, 3)                      # (3, clip_len, 224, 224)
    return v


def predict_video(frames: np.ndarray, model: torch.nn.Module,
                  device: torch.device, ef_idx: int) -> float:
    """Average EF prediction over NUM_CLIPS random clips."""
    clips = [sample_clip(frames) for _ in range(NUM_CLIPS)]
    batch = torch.stack(clips, dim=0).to(device)   # (NUM_CLIPS, 3, 16, 224, 224)
    with torch.inference_mode():
        out = model(batch)
    pred_ef = out['EF'].squeeze(1).cpu().numpy()   # (NUM_CLIPS,)
    return float(pred_ef.mean())


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",     type=int, default=1)
    parser.add_argument("--view",    default="4CH", choices=["4CH", "2CH", "both"])
    parser.add_argument("--out_csv", default=os.path.join(PANECHO_DIR, "camus_ef_predictions.csv"))
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # Load PanEcho from local repo (weights already cached)
    sys.path.insert(0, PANECHO_DIR)
    model = torch.hub.load(PANECHO_DIR, 'PanEcho', source='local',
                           pretrained=True, force_reload=False)
    model.to(device).eval()
    print("[model] PanEcho loaded")

    df = pd.read_csv(CAMUS_CSV)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if args.view != "both":
        test_df = test_df[test_df["view"] == args.view].reset_index(drop=True)
    print(f"[data] CAMUS {args.view} test set: {len(test_df)} samples")

    # EF task index (for reference, output is dict keyed 'EF')
    results = []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
        try:
            frames = load_camus_frames(row["path"])
            pred   = predict_video(frames, model, device, ef_idx=None)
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
    print(f"  Model: PanEcho (zero-shot, trained on YNHHS)")
    print(f"{'='*55}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"{'='*55}")
    print(f"[done] Predictions saved to: {args.out_csv}")


if __name__ == "__main__":
    main()
