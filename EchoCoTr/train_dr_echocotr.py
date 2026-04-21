"""
EchoCoTr with aggressive domain-randomization (DR) augmentations.
Source data: EchoNet-Dynamic only. Zero-shot eval on Pediatric + CAMUS.

Augmentations (applied in [0,255] float pixel space, before mean/std norm):
  - random gamma (0.5..2.0)
  - random brightness shift (±25)
  - random contrast (0.7..1.3)
  - random grayscale (force mean across channels; CAMUS is grayscale)
  - Gaussian noise (sigma 0..15)
  - speckle noise (x * (1 + N(0,0.15)))
  - random frame-rate jitter (freq 2..6 instead of fixed 4)
  - random spatial resize + crop (aspect/scale variation)
"""
import argparse, math, os, sys, time, random
import cv2, nibabel as nib, numpy as np, pandas as pd
import sklearn.metrics, torch, tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.uniformer import uniformer_small

DYNAMIC_ROOT   = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
CAMUS_CSV      = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
SIZE = 112


def set_seed(s=0):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    np.random.seed(s); random.seed(s)


def load_avi(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(fr).astype(np.float32).transpose(3, 0, 1, 2)


def load_nifti(path):
    arr = nib.load(path).get_fdata()
    arr = np.clip(arr, 0, 255).astype(np.float32)
    fs = [cv2.resize(arr[:, :, t], (SIZE, SIZE)) for t in range(arr.shape[2])]
    arr = np.stack(fs, axis=0)
    return np.stack([arr, arr, arr], axis=0)


def sample_clip(video, frames, frequency):
    c, t, h, w = video.shape
    need = frames * frequency
    if t < need:
        reps = math.ceil(need / t)
        video = np.concatenate([video] * reps, axis=1)
        t = video.shape[1]
    start = np.random.randint(0, t - (frames - 1) * frequency)
    idx = start + np.arange(frames) * frequency
    return video[:, idx, :, :]


def dr_augment(video):
    """video: (3, T, H, W) float32 in [0,255]. Returns augmented copy in [0,255]."""
    v = video.copy()

    # gamma
    if np.random.rand() < 0.8:
        g = np.random.uniform(0.5, 2.0)
        v = 255.0 * (np.clip(v, 0, 255) / 255.0) ** g

    # brightness shift
    if np.random.rand() < 0.8:
        v = v + np.random.uniform(-25, 25)

    # contrast
    if np.random.rand() < 0.8:
        a = np.random.uniform(0.7, 1.3)
        m = v.mean()
        v = (v - m) * a + m

    # random grayscale
    if np.random.rand() < 0.5:
        gray = v.mean(axis=0, keepdims=True)
        v = np.broadcast_to(gray, v.shape).copy()

    # gaussian noise
    if np.random.rand() < 0.6:
        s = np.random.uniform(0, 15)
        v = v + np.random.randn(*v.shape).astype(np.float32) * s

    # speckle
    if np.random.rand() < 0.5:
        v = v * (1.0 + np.random.randn(*v.shape).astype(np.float32) * 0.15)

    # spatial: random resize+crop to simulate aspect variation
    if np.random.rand() < 0.7:
        c, t, h, w = v.shape
        sh = np.random.uniform(0.85, 1.15)
        sw = np.random.uniform(0.85, 1.15)
        nh, nw = max(int(h * sh), SIZE), max(int(w * sw), SIZE)
        out = np.empty((c, t, nh, nw), dtype=np.float32)
        for ti in range(t):
            for ci in range(c):
                out[ci, ti] = cv2.resize(v[ci, ti], (nw, nh))
        # crop back to SIZE
        y0 = np.random.randint(0, nh - SIZE + 1)
        x0 = np.random.randint(0, nw - SIZE + 1)
        v = out[:, :, y0:y0 + SIZE, x0:x0 + SIZE]

    return np.clip(v, 0, 255).astype(np.float32)


class DynamicDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, mean, std, frames=36, frequency=4,
                 augment=False, freq_jitter=False):
        self.root = root
        self.mean, self.std = mean, std
        self.frames, self.frequency = frames, frequency
        self.augment, self.freq_jitter = augment, freq_jitter
        df = pd.read_csv(os.path.join(root, "FileList.csv"))
        df = df[df["Split"].str.upper() == split.upper()].reset_index(drop=True)
        self.fnames = [f + ".avi" if not str(f).endswith('.avi') else f for f in df["FileName"].values]
        self.efs = df["EF"].values.astype(np.float32)

    def __len__(self): return len(self.fnames)

    def __getitem__(self, idx):
        v = load_avi(os.path.join(self.root, "Videos", self.fnames[idx]))
        if self.augment:
            v = dr_augment(v)
        freq = self.frequency
        if self.freq_jitter and self.augment:
            freq = np.random.choice([2, 3, 4, 5, 6])
        clip = sample_clip(v, self.frames, freq)
        clip = (clip - self.mean.reshape(3, 1, 1, 1)) / self.std.reshape(3, 1, 1, 1)
        return torch.from_numpy(clip.astype(np.float32)), np.float32(self.efs[idx])


class PediatricDataset(torch.utils.data.Dataset):
    def __init__(self, root, fold, mean, std, frames=36, frequency=4):
        df = pd.read_csv(os.path.join(root, "FileList.csv"))
        df = df[df["Split"].astype(str) == str(fold)].reset_index(drop=True)
        self.root, self.mean, self.std = root, mean, std
        self.frames, self.frequency = frames, frequency
        self.fnames = df["FileName"].values
        self.efs = df["EF"].values.astype(np.float32)

    def __len__(self): return len(self.fnames)

    def __getitem__(self, idx):
        v = load_avi(os.path.join(self.root, "Videos", self.fnames[idx]))
        clip = sample_clip(v, self.frames, self.frequency)
        clip = (clip - self.mean.reshape(3, 1, 1, 1)) / self.std.reshape(3, 1, 1, 1)
        return torch.from_numpy(clip.astype(np.float32)), np.float32(self.efs[idx])


class CAMUSDataset(torch.utils.data.Dataset):
    def __init__(self, mean, std, frames=36, frequency=4):
        df = pd.read_csv(CAMUS_CSV)
        df = df[(df["split"] == "test") & (df["view"] == "4CH")].reset_index(drop=True)
        self.paths = df["path"].values
        self.efs = df["EF"].values.astype(np.float32)
        self.mean, self.std = mean, std
        self.frames, self.frequency = frames, frequency

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        v = load_nifti(self.paths[idx])
        clip = sample_clip(v, self.frames, self.frequency)
        clip = (clip - self.mean.reshape(3, 1, 1, 1)) / self.std.reshape(3, 1, 1, 1)
        return torch.from_numpy(clip.astype(np.float32)), np.float32(self.efs[idx])


def run_epoch(model, loader, train, optimizer, device):
    model.train(train)
    tot, n, ys, yh = 0., 0, [], []
    with torch.set_grad_enabled(train):
        for v, ef in tqdm.tqdm(loader, leave=False):
            v, ef = v.to(device), ef.to(device)
            o = model(v).squeeze(1)
            loss = torch.nn.functional.mse_loss(o, ef)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            tot += loss.item() * v.size(0); n += v.size(0)
            ys.append(ef.cpu().numpy()); yh.append(o.detach().cpu().numpy())
    return tot / n, np.concatenate(ys), np.concatenate(yh)


@torch.no_grad()
def eval_dataset_paths(model, items, loader_fn, mean, std, device,
                       frames=36, frequency=4, n_clips=10, desc=""):
    """items: list of (path, ef). Loads each video once, samples n_clips, averages."""
    model.eval()
    ys, yhats = [], []
    for path, ef in tqdm.tqdm(items, desc=desc):
        try: v = loader_fn(path)
        except Exception as e:
            print(f"  skip {path}: {e}"); continue
        v = (v - mean.reshape(3,1,1,1)) / std.reshape(3,1,1,1)
        preds = []
        for _ in range(n_clips):
            clip = sample_clip(v, frames, frequency)
            x = torch.from_numpy(clip.astype(np.float32)).unsqueeze(0).to(device)
            preds.append(model(x).item())
        ys.append(float(ef)); yhats.append(float(np.mean(preds)))
        torch.cuda.empty_cache()
    ys, yh = np.array(ys), np.array(yhats)
    mae = np.abs(ys - yh).mean()
    rmse = np.sqrt(((ys - yh) ** 2).mean())
    r2 = sklearn.metrics.r2_score(ys, yh) if len(ys) > 1 else float("nan")
    print(f"  {desc}: n={len(ys)} MAE={mae:.3f} RMSE={rmse:.3f} R²={r2:.4f}")
    return dict(mae=mae, rmse=rmse, r2=r2, n=len(ys), ys=ys, yh=yh)


def dynamic_items(split="TEST"):
    df = pd.read_csv(os.path.join(DYNAMIC_ROOT, "FileList.csv"))
    df = df[df["Split"].str.upper() == split].reset_index(drop=True)
    out = []
    for i in range(len(df)):
        fn = df["FileName"].iloc[i]
        if not str(fn).endswith(".avi"): fn = fn + ".avi"
        out.append((os.path.join(DYNAMIC_ROOT, "Videos", fn), float(df["EF"].iloc[i])))
    return out


def pediatric_items(fold=9):
    df = pd.read_csv(os.path.join(PEDIATRIC_ROOT, "FileList.csv"))
    df = df[df["Split"].astype(str) == str(fold)].reset_index(drop=True)
    return [(os.path.join(PEDIATRIC_ROOT, "Videos", df["FileName"].iloc[i]),
             float(df["EF"].iloc[i])) for i in range(len(df))]


def camus_items():
    df = pd.read_csv(CAMUS_CSV)
    df = df[(df["split"] == "test") & (df["view"] == "4CH")].reset_index(drop=True)
    return [(df["path"].iloc[i], float(df["EF"].iloc[i])) for i in range(len(df))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="output_echocotr_dr")
    p.add_argument("--weights", default="pretrained/uniformer_small_k400_16x8.pth")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lr_step", type=int, default=15)
    p.add_argument("--frames", type=int, default=36)
    p.add_argument("--frequency", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--skip_train", action="store_true")
    args = p.parse_args()

    os.makedirs(args.output, exist_ok=True)
    set_seed(0)
    device = torch.device("cuda")

    # Reuse mean/std from baseline EchoCoTr run
    mean = np.load("output_echocotr/mean.npy")
    std  = np.load("output_echocotr/std.npy")
    np.save(os.path.join(args.output, "mean.npy"), mean)
    np.save(os.path.join(args.output, "std.npy"),  std)
    print(f"[stats] mean={mean}, std={std}")

    model = uniformer_small()
    ckpt = torch.load(args.weights, map_location="cpu")
    state = ckpt.get("model", ckpt)
    msg = model.load_state_dict(state, strict=False)
    print(f"[init] pretrained missing={len(msg.missing_keys)} unexp={len(msg.unexpected_keys)}")
    model.head = torch.nn.Linear(model.head.in_features, 1)
    model.head.bias.data[0] = 55.6
    model.to(device)

    if not args.skip_train:
        train_ds = DynamicDataset(DYNAMIC_ROOT, "train", mean, std,
                                  args.frames, args.frequency,
                                  augment=True, freq_jitter=True)
        val_ds   = DynamicDataset(DYNAMIC_ROOT, "val", mean, std,
                                  args.frames, args.frequency)
        print(f"[data] train={len(train_ds)} val={len(val_ds)}")

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=args.lr_step)
        best = float("inf")

        log = os.path.join(args.output, "train_log.csv")
        with open(log, "w") as f: f.write("epoch,phase,loss,mae,r2\n")

        for e in range(args.epochs):
            for phase, ds in [("train", train_ds), ("val", val_ds)]:
                ld = torch.utils.data.DataLoader(
                    ds, batch_size=args.batch_size, shuffle=(phase == "train"),
                    num_workers=args.num_workers, pin_memory=True,
                    drop_last=(phase == "train"))
                loss, y, yh = run_epoch(model, ld, phase == "train", opt, device)
                r2 = sklearn.metrics.r2_score(y, yh)
                mae = np.abs(y - yh).mean()
                print(f"Epoch {e:3d} [{phase}] loss={loss:.4f} MAE={mae:.3f} R²={r2:.4f}")
                with open(log, "a") as f: f.write(f"{e},{phase},{loss:.6f},{mae:.4f},{r2:.6f}\n")
                if phase == "val":
                    state = {"epoch": e, "state_dict": model.state_dict(),
                             "loss": loss, "mean": mean, "std": std}
                    torch.save(state, os.path.join(args.output, "checkpoint.pt"))
                    if loss < best:
                        best = loss
                        torch.save(state, os.path.join(args.output, "best.pt"))
                        print(f"  → saved best (val={loss:.4f})")
            sch.step()

    # Eval
    best_path = os.path.join(args.output, "best.pt")
    st = torch.load(best_path, map_location="cpu")
    model.load_state_dict(st["state_dict"])
    mean = st.get("mean", mean); std = st.get("std", std)
    model.to(device).eval()
    print(f"\n[eval] best epoch={st['epoch']} val_loss={st['loss']:.4f}")

    results = {}
    for name, items, loader_fn in [
        ("Dynamic",   dynamic_items("TEST"), load_avi),
        ("Pediatric", pediatric_items(9),    load_avi),
        ("CAMUS",     camus_items(),         load_nifti),
    ]:
        r = eval_dataset_paths(model, items, loader_fn, mean, std, device,
                               args.frames, args.frequency, 10, name)
        results[name] = r
        pd.DataFrame({"GT_EF": r["ys"], "Pred_EF": r["yh"]}).to_csv(
            os.path.join(args.output, f"{name.lower()}_preds.csv"), index=False)

    print("\n" + "=" * 50)
    for k, r in results.items():
        print(f"  {k:10s}  MAE={r['mae']:.3f}  RMSE={r['rmse']:.3f}  R²={r['r2']:.4f}")
    pd.DataFrame([{"dataset": k, **{kk: r[kk] for kk in ("mae","rmse","r2","n")}}
                  for k, r in results.items()]).to_csv(
        os.path.join(args.output, "summary.csv"), index=False)


if __name__ == "__main__":
    main()
