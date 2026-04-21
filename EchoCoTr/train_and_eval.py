"""
Train EchoCoTr (UniFormer-Small) on EchoNet-Dynamic, then evaluate OOD on:
  - EchoNet-Dynamic TEST (in-distribution)
  - EchoNet-Pediatric A4C fold-9
  - CAMUS 4CH test set
"""

import math
import os
import sys
import time
import random
import argparse
import collections

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import sklearn.metrics
import torch
import torchvision
import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.uniformer import uniformer_small

DYNAMIC_ROOT   = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
CAMUS_CSV      = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"


# ─── reproducibility ──────────────────────────────────────────────────────────
def set_seed(s=0):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(s)
    random.seed(s)
    os.environ['PYTHONHASHSEED'] = str(s)


# ─── dataset ──────────────────────────────────────────────────────────────────
def load_avi(path):
    """Load AVI → float32 array (3, T, H, W) in [0,255]."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    video = np.stack(frames).astype(np.float32)  # (T, H, W, 3)
    return video.transpose(3, 0, 1, 2)            # (3, T, H, W)


def load_nifti(path):
    """Load CAMUS NIfTI → float32 array (3, T, H, W) in [0,255]."""
    arr = nib.load(path).get_fdata()              # (H, W, T)
    arr = np.clip(arr, 0, 255).astype(np.float32)
    arr = arr.transpose(2, 0, 1)                  # (T, H, W)
    arr = np.stack([arr, arr, arr], axis=0)       # (3, T, H, W)
    return arr


def sample_clip(video, frames, frequency):
    """Sample a fixed-length clip with given stride; tile if too short."""
    c, t, h, w = video.shape
    needed = frames * frequency
    if t < needed:
        reps = math.ceil(needed / t)
        video = np.concatenate([video] * reps, axis=1)
        t = video.shape[1]
    start = np.random.choice(t - (frames - 1) * frequency, 1)[0]
    idx = start + np.arange(frames) * frequency
    return video[:, idx, :, :]


def normalize(video, mean, std):
    video = video.astype(np.float32)
    video -= mean.reshape(3, 1, 1, 1)
    video /= std.reshape(3, 1, 1, 1)
    return video


class DynamicDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, mean, std, frames=36, frequency=4, pad=None):
        self.root = root
        self.mean = mean
        self.std = std
        self.frames = frames
        self.frequency = frequency
        self.pad = pad
        df = pd.read_csv(os.path.join(root, "FileList.csv"))
        df = df[df["Split"].str.upper() == split.upper()].reset_index(drop=True)
        self.fnames = [f"{r['FileName']}.avi" if not str(r['FileName']).endswith('.avi') else r['FileName']
                       for _, r in df.iterrows()]
        self.efs = df["EF"].values.astype(np.float32)

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        path = os.path.join(self.root, "Videos", self.fnames[idx])
        video = load_avi(path)
        video = normalize(video, self.mean, self.std)
        clip = sample_clip(video, self.frames, self.frequency)
        if self.pad is not None:
            c, t, h, w = clip.shape
            padded = np.zeros((c, t, h + 2*self.pad, w + 2*self.pad), dtype=clip.dtype)
            padded[:, :, self.pad:-self.pad, self.pad:-self.pad] = clip
            i, j = np.random.randint(0, 2*self.pad, 2)
            clip = padded[:, :, i:i+h, j:j+w]
        return torch.from_numpy(clip), np.float32(self.efs[idx])


class PediatricDataset(torch.utils.data.Dataset):
    def __init__(self, root, fold, mean, std, frames=36, frequency=4):
        self.root = root
        self.mean = mean
        self.std = std
        self.frames = frames
        self.frequency = frequency
        df = pd.read_csv(os.path.join(root, "FileList.csv"))
        test_df = df[df["Split"] == fold].reset_index(drop=True)
        self.fnames = test_df["FileName"].values
        self.efs = test_df["EF"].values.astype(np.float32)

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        path = os.path.join(self.root, "Videos", self.fnames[idx])
        video = load_avi(path)
        video = normalize(video, self.mean, self.std)
        clip = sample_clip(video, self.frames, self.frequency)
        return torch.from_numpy(clip), np.float32(self.efs[idx])


class CAMUSDataset(torch.utils.data.Dataset):
    def __init__(self, mean, std, frames=36, frequency=4):
        self.mean = mean
        self.std = std
        self.frames = frames
        self.frequency = frequency
        df = pd.read_csv(CAMUS_CSV)
        df = df[(df["split"] == "test") & (df["view"] == "4CH")].reset_index(drop=True)
        self.paths = df["path"].values
        self.efs = df["EF"].values.astype(np.float32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        video = load_nifti(self.paths[idx])
        video = normalize(video, self.mean, self.std)
        clip = sample_clip(video, self.frames, self.frequency)
        return torch.from_numpy(clip), np.float32(self.efs[idx])


# ─── mean/std computation ─────────────────────────────────────────────────────
def compute_mean_std(dataset, num_samples=128, batch_size=8, num_workers=4):
    if len(dataset) > num_samples:
        dataset = torch.utils.data.Subset(
            dataset, np.random.choice(len(dataset), num_samples, replace=False))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                          num_workers=num_workers, shuffle=True)
    n, s1, s2 = 0, np.zeros(3), np.zeros(3)
    for video, _ in tqdm.tqdm(loader, desc="Computing mean/std"):
        v = video.permute(1, 0, 2, 3, 4).contiguous().view(3, -1).numpy()
        s1 += v.sum(axis=1)
        s2 += (v ** 2).sum(axis=1)
        n  += v.shape[1]
    mean = (s1 / n).astype(np.float32)
    std  = np.sqrt(s2 / n - mean ** 2).astype(np.float32)
    return mean, std


# ─── train / eval epoch ───────────────────────────────────────────────────────
def run_epoch(model, loader, train, optimizer, device):
    model.train(train)
    total_loss, n = 0., 0
    ys, yhats = [], []

    with torch.set_grad_enabled(train):
        for video, ef in tqdm.tqdm(loader, leave=False):
            video, ef = video.to(device), ef.to(device)
            out = model(video).squeeze(1)
            loss = torch.nn.functional.mse_loss(out, ef)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * video.size(0)
            n += video.size(0)
            ys.append(ef.cpu().numpy())
            yhats.append(out.detach().cpu().numpy())

    return total_loss / n, np.concatenate(ys), np.concatenate(yhats)


# ─── evaluate on a dataset ────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_dataset(model, dataset, device, batch_size=16, num_workers=4, n_clips=10, desc=""):
    """Average n_clips random clips per video for robust test-time evaluation."""
    model.eval()
    ys, yhats = [], []
    for i in tqdm.tqdm(range(len(dataset)), desc=desc):
        video_preds = []
        for _ in range(n_clips):
            clip, ef = dataset[i]
            clip = clip.unsqueeze(0).to(device)
            pred = model(clip).item()
            video_preds.append(pred)
            gt = float(ef)
        ys.append(gt)
        yhats.append(np.mean(video_preds))

    ys, yhats = np.array(ys), np.array(yhats)
    mae  = np.abs(ys - yhats).mean()
    rmse = np.sqrt(((ys - yhats) ** 2).mean())
    r2   = sklearn.metrics.r2_score(ys, yhats)
    return ys, yhats, mae, rmse, r2


def print_results(name, n, mae, rmse, r2):
    print(f"\n{'='*55}")
    print(f"  {name}  (n={n})")
    print(f"  Model: EchoCoTr (UniFormer-Small)")
    print(f"{'='*55}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"{'='*55}")


# ─── main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",         type=int, default=1)
    parser.add_argument("--epochs",      type=int, default=45)
    parser.add_argument("--batch_size",  type=int, default=16)
    parser.add_argument("--lr",          type=float, default=1e-4)
    parser.add_argument("--weight_decay",type=float, default=1e-4)
    parser.add_argument("--lr_step",     type=int, default=15)
    parser.add_argument("--frames",      type=int, default=36)
    parser.add_argument("--frequency",   type=int, default=4)
    parser.add_argument("--weights",     default="pretrained/uniformer_small_k400_16x8.pth")
    parser.add_argument("--output",      default="output_echocotr")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--skip_train",  action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    set_seed(0)

    device = torch.device(f"cuda:{args.gpu}")
    print(f"[device] {device}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = uniformer_small()
    if args.weights:
        ckpt = torch.load(args.weights, map_location="cpu")
        state = ckpt.get("model", ckpt)
        msg = model.load_state_dict(state, strict=False)
        print(f"[weights] loaded {args.weights} | missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")
    model.head = torch.nn.Linear(model.head.in_features, 1)
    model.head.bias.data[0] = 55.6
    model.to(device)

    # ── Mean/Std from training set ────────────────────────────────────────────
    tmp_ds = DynamicDataset(DYNAMIC_ROOT, "train", mean=np.zeros(3), std=np.ones(3),
                             frames=args.frames, frequency=args.frequency)
    mean, std = compute_mean_std(tmp_ds)
    print(f"[stats] mean={mean}, std={std}")
    np.save(os.path.join(args.output, "mean.npy"), mean)
    np.save(os.path.join(args.output, "std.npy"),  std)

    # ── Training ──────────────────────────────────────────────────────────────
    if not args.skip_train:
        train_ds = DynamicDataset(DYNAMIC_ROOT, "train", mean, std,
                                   frames=args.frames, frequency=args.frequency, pad=12)
        val_ds   = DynamicDataset(DYNAMIC_ROOT, "val",   mean, std,
                                   frames=args.frames, frequency=args.frequency)

        optimizer   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step)

        best_loss = float("inf")
        log_path  = os.path.join(args.output, "train_log.csv")
        with open(log_path, "w") as f:
            f.write("epoch,phase,loss,r2\n")

        for epoch in range(args.epochs):
            for phase, ds in [("train", train_ds), ("val", val_ds)]:
                loader = torch.utils.data.DataLoader(
                    ds, batch_size=args.batch_size, shuffle=(phase == "train"),
                    num_workers=args.num_workers, pin_memory=True,
                    drop_last=(phase == "train"))
                loss, y, yhat = run_epoch(model, loader, phase == "train", optimizer, device)
                r2 = sklearn.metrics.r2_score(y, yhat)
                mae = np.abs(y - yhat).mean()
                print(f"Epoch {epoch:3d} [{phase}]  loss={loss:.4f}  MAE={mae:.3f}  R²={r2:.4f}")
                with open(log_path, "a") as f:
                    f.write(f"{epoch},{phase},{loss:.6f},{r2:.6f}\n")

                if phase == "val":
                    ckpt = {"epoch": epoch, "state_dict": model.state_dict(),
                            "loss": loss, "r2": r2, "mean": mean, "std": std}
                    torch.save(ckpt, os.path.join(args.output, "checkpoint.pt"))
                    if loss < best_loss:
                        torch.save(ckpt, os.path.join(args.output, "best.pt"))
                        best_loss = loss
                        print(f"  → saved best (val_loss={loss:.4f})")

            lr_scheduler.step()

    # ── Load best checkpoint for evaluation ───────────────────────────────────
    best_path = os.path.join(args.output, "best.pt")
    ckpt = torch.load(best_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    mean = ckpt.get("mean", mean)
    std  = ckpt.get("std",  std)
    model.to(device).eval()
    print(f"\n[eval] Loaded best checkpoint (epoch={ckpt['epoch']}, val_loss={ckpt['loss']:.4f})")

    results = {}

    # EchoNet-Dynamic TEST
    dyn_test = DynamicDataset(DYNAMIC_ROOT, "test", mean, std, args.frames, args.frequency)
    ys, yhats, mae, rmse, r2 = evaluate_dataset(model, dyn_test, device, desc="EchoNet-Dynamic TEST")
    print_results("EchoNet-Dynamic TEST", len(ys), mae, rmse, r2)
    results["dynamic"] = dict(mae=mae, rmse=rmse, r2=r2, n=len(ys))
    pd.DataFrame({"GT_EF": ys, "Pred_EF": yhats}).to_csv(
        os.path.join(args.output, "dynamic_preds.csv"), index=False)

    # EchoNet-Pediatric OOD
    ped_test = PediatricDataset(PEDIATRIC_ROOT, fold=9, mean=mean, std=std,
                                 frames=args.frames, frequency=args.frequency)
    ys, yhats, mae, rmse, r2 = evaluate_dataset(model, ped_test, device, desc="EchoNet-Pediatric")
    print_results("EchoNet-Pediatric A4C (fold-9) OOD", len(ys), mae, rmse, r2)
    results["pediatric"] = dict(mae=mae, rmse=rmse, r2=r2, n=len(ys))
    pd.DataFrame({"GT_EF": ys, "Pred_EF": yhats}).to_csv(
        os.path.join(args.output, "pediatric_preds.csv"), index=False)

    # CAMUS OOD
    camus_test = CAMUSDataset(mean=mean, std=std, frames=args.frames, frequency=args.frequency)
    ys, yhats, mae, rmse, r2 = evaluate_dataset(model, camus_test, device, desc="CAMUS 4CH")
    print_results("CAMUS 4CH test OOD", len(ys), mae, rmse, r2)
    results["camus"] = dict(mae=mae, rmse=rmse, r2=r2, n=len(ys))
    pd.DataFrame({"GT_EF": ys, "Pred_EF": yhats}).to_csv(
        os.path.join(args.output, "camus_preds.csv"), index=False)

    # Summary
    print("\n\n===== FINAL SUMMARY =====")
    print(f"{'Dataset':<30} {'MAE':>6} {'RMSE':>6} {'R²':>7}")
    print("-" * 50)
    for name, r in results.items():
        print(f"{name:<30} {r['mae']:>6.2f} {r['rmse']:>6.2f} {r['r2']:>7.3f}")

    pd.DataFrame(results).T.to_csv(os.path.join(args.output, "summary.csv"))
    print(f"\n[done] results saved to {args.output}/")


if __name__ == "__main__":
    main()
