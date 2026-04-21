"""
Zero-shot EF prediction using PanEcho on:
  - EchoNet-Dynamic TEST  (OOD for PanEcho — trained on YNHHS)
  - EchoNet-Pediatric A4C fold-9 (OOD)

Preprocessing matches PanEcho's own dataset.py:
  frames: 16, resize: 256x256, CenterCrop: 224x224,
  scale to [0,1], ImageNet normalize.
Multiple clips per video are averaged.
"""

import os
import math
import argparse
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from torchvision import tv_tensors
from tqdm import tqdm

DYNAMIC_ROOT   = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"

CLIP_LEN   = 16
NUM_CLIPS  = 4   # average over N random clips per video
IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Same transform as PanEcho dataset.py (test/val mode)
transform = v2.Compose([
    v2.CenterCrop(size=(IMAGE_SIZE, IMAGE_SIZE)),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def load_clip(video_path: str, clip_len: int = 16) -> torch.Tensor:
    """
    Load a random clip of `clip_len` frames from a video.
    Frames resized to 256×256. Returns (3, F, H, W) float32.
    """
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_count < clip_len:
        start_idx = 0
    else:
        start_idx = np.random.randint(0, frame_count - clip_len + 1)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx - 1)

    frames = []
    last_frame = None
    for i in range(clip_len):
        if i < frame_count:
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                last_frame = frame
            else:
                frame = last_frame if last_frame is not None else np.zeros((256, 256, 3), dtype=np.uint8)
        else:
            frame = last_frame if last_frame is not None else np.zeros((256, 256, 3), dtype=np.uint8)
        frames.append(frame)
    cap.release()

    v = np.stack(frames, axis=0)           # (F, H, W, 3)  BGR
    v = tv_tensors.Video(np.transpose(v, (0, 3, 1, 2)))  # (F, 3, H, W)
    v = transform(v)                        # (F, 3, 224, 224)
    v = v.permute(1, 0, 2, 3)              # (3, F, 224, 224)
    return v


class EchoNetDynamicDataset(Dataset):
    def __init__(self, root, split="TEST", num_clips=4):
        df = pd.read_csv(os.path.join(root, "FileList.csv"))
        self.df = df[df["Split"] == split].reset_index(drop=True)
        self.video_dir = os.path.join(root, "Videos")
        self.num_clips = num_clips

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        path = os.path.join(self.video_dir, row["FileName"] + ".avi")
        ef   = torch.tensor(float(row["EF"]), dtype=torch.float32)
        clips = torch.stack([load_clip(path) for _ in range(self.num_clips)], dim=0)  # (N, 3, F, H, W)
        return clips, ef


class EchoPediatricDataset(Dataset):
    def __init__(self, root, fold=9, num_clips=4):
        df = pd.read_csv(os.path.join(root, "FileList.csv"))
        self.df = df[df["Split"] == fold].reset_index(drop=True)
        self.video_dir = os.path.join(root, "Videos")
        self.num_clips = num_clips

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        path = os.path.join(self.video_dir, row["FileName"])
        ef   = torch.tensor(float(row["EF"]), dtype=torch.float32)
        clips = torch.stack([load_clip(path) for _ in range(self.num_clips)], dim=0)  # (N, 3, F, H, W)
        return clips, ef


def compute_metrics(gt, pred):
    mae  = float(np.abs(gt - pred).mean())
    rmse = float(np.sqrt(((gt - pred) ** 2).mean()))
    r2   = float(1 - ((gt - pred) ** 2).sum() / ((gt - gt.mean()) ** 2).sum())
    return mae, rmse, r2


@torch.inference_mode()
def evaluate(model, loader, device, label):
    gts, preds = [], []
    for clips, targets in tqdm(loader, desc=label):
        # clips: (B, N, 3, F, H, W)
        B, N, C, F, H, W = clips.shape
        clips = clips.view(B * N, C, F, H, W).to(device)
        out = model(clips)                          # (B*N,) or dict
        ef  = out["EF"].squeeze(-1).cpu()           # (B*N,)
        ef  = ef.view(B, N).mean(dim=1).numpy()     # (B,) — average over clips
        preds.extend(ef.tolist())
        gts.extend(targets.numpy().tolist())

    gt   = np.array(gts)
    pred = np.array(preds)
    mae, rmse, r2 = compute_metrics(gt, pred)
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"  n={len(gt)}")
    print(f"  MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    print(f"{'='*55}")
    return mae, rmse, r2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu",         type=int, default=2)
    p.add_argument("--batch_size",  type=int, default=8)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--num_clips",   type=int, default=4,
                   help="Number of random clips to average per video")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}")

    print("[PanEcho] Loading model via torch.hub...")
    model = torch.hub.load("CarDS-Yale/PanEcho", "PanEcho", force_reload=False)
    model.to(device).eval()
    print("[PanEcho] Model loaded.")

    dynamic_ds   = EchoNetDynamicDataset(DYNAMIC_ROOT,   split="TEST", num_clips=args.num_clips)
    pediatric_ds = EchoPediatricDataset(PEDIATRIC_ROOT, fold=9,       num_clips=args.num_clips)

    dynamic_loader   = DataLoader(dynamic_ds,   batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=True)
    pediatric_loader = DataLoader(pediatric_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=True)

    evaluate(model, dynamic_loader,   device, "EchoNet-Dynamic TEST (zero-shot)")
    evaluate(model, pediatric_loader, device, "EchoNet-Pediatric A4C fold-9 (zero-shot OOD)")

    print("\n  Reference — EchoNet R(2+1)D (task-specific, trained on EchoNet-Dynamic):")
    print("  Dynamic TEST: MAE=4.1, R²=0.81")
    print("  Pediatric OOD: MAE=6.0, R²=0.573")


if __name__ == "__main__":
    main()
