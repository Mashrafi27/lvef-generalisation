"""Minimal CAMUS-only eval for EchoCoTr. Skips Dynamic/Pediatric."""
import math, os, sys, torch, numpy as np, pandas as pd, nibabel as nib, sklearn.metrics, tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.uniformer import uniformer_small

CAMUS_CSV = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
OUTPUT    = "output_echocotr"

def load_nifti(path):
    arr = nib.load(path).get_fdata()                   # (H, W, T)
    arr = np.clip(arr, 0, 255).astype(np.float32)
    # Resize spatial to 112×112
    import cv2
    frames = []
    for t in range(arr.shape[2]):
        f = cv2.resize(arr[:, :, t], (112, 112))
        frames.append(f)
    arr = np.stack(frames, axis=0)                     # (T, 112, 112)
    arr = np.stack([arr, arr, arr], axis=0)            # (3, T, 112, 112)
    return arr

def sample_clip(video, frames=36, frequency=4):
    c, t, h, w = video.shape
    needed = frames * frequency
    if t < needed:
        reps = math.ceil(needed / t)
        video = np.concatenate([video] * reps, axis=1)
        t = video.shape[1]
    start = np.random.randint(0, t - (frames - 1) * frequency)
    idx = start + np.arange(frames) * frequency
    return video[:, idx, :, :]

def main():
    # Load mean/std from saved files
    mean = np.load(os.path.join(OUTPUT, "mean.npy"))
    std  = np.load(os.path.join(OUTPUT, "std.npy"))
    print(f"mean={mean}, std={std}")

    device = torch.device("cuda:0")

    # Load model — replace head BEFORE loading state dict
    model = uniformer_small()
    model.head = torch.nn.Linear(model.head.in_features, 1)
    model.head.bias.data[0] = 55.6
    ckpt = torch.load(os.path.join(OUTPUT, "best.pt"), map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    print(f"Loaded checkpoint epoch={ckpt['epoch']}")

    # CAMUS dataset
    df = pd.read_csv(CAMUS_CSV)
    df = df[(df["split"] == "test") & (df["view"] == "4CH")].reset_index(drop=True)
    print(f"CAMUS test 4CH: {len(df)} samples")

    ys, yhats = [], []
    n_clips = 10

    for i in tqdm.tqdm(range(len(df))):
        path = df["path"].iloc[i]
        ef   = float(df["EF"].iloc[i])
        video = load_nifti(path)
        video = (video - mean.reshape(3,1,1,1)) / std.reshape(3,1,1,1)

        preds = []
        for _ in range(n_clips):
            clip = sample_clip(video)
            x = torch.from_numpy(clip).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(x).item()
            preds.append(pred)
            torch.cuda.empty_cache()

        ys.append(ef)
        yhats.append(np.mean(preds))

    ys, yhats = np.array(ys), np.array(yhats)
    mae  = np.abs(ys - yhats).mean()
    rmse = np.sqrt(((ys - yhats)**2).mean())
    r2   = sklearn.metrics.r2_score(ys, yhats)

    print(f"\n{'='*50}")
    print(f"  EchoCoTr — CAMUS 4CH OOD  (n={len(ys)})")
    print(f"{'='*50}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"{'='*50}")

    pd.DataFrame({"GT_EF": ys, "Pred_EF": yhats}).to_csv(
        os.path.join(OUTPUT, "camus_preds.csv"), index=False)
    print(f"Saved to {OUTPUT}/camus_preds.csv")

if __name__ == "__main__":
    main()
