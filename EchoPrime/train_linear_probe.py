"""
Linear probe on EchoPrime backbone for LVEF regression.

Freeze the pretrained MViT-V2-S backbone (512-d output), train a fresh
Linear(512→1) head on EchoNet-Dynamic TRAIN. Evaluate on Dynamic TEST /
Pediatric fold-9 / CAMUS 4CH.

EchoPrime's default "head" is kNN retrieval over a reference database.
Here we replace it with a learned linear regressor calibrated to
EchoNet-Dynamic, testing whether the FM representations generalise OOD
better than the retrieval-based approach.
"""
import math, os, sys, cv2, nibabel as nib, numpy as np, pandas as pd
import sklearn.metrics, torch, torchvision, tqdm

DYNAMIC_ROOT   = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
CAMUS_CSV      = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
WEIGHTS_PATH   = "/home/ahmedaly/Mashrafi/EchoPrime/model_data/weights/echo_prime_encoder.pt"
OUTPUT         = "output_probe"

VIDEO_SIZE    = 224
FRAMES_TAKE   = 32
FRAME_STRIDE  = 2      # → 16 frames
CLIP_LEN      = 16
MEAN = torch.tensor([29.110628, 28.076836, 29.096405]).reshape(3, 1, 1, 1)
STD  = torch.tensor([47.989223, 46.456997, 47.20083 ]).reshape(3, 1, 1, 1)


# ---- preprocessing (matches EchoPrime infer_ef.py) -----------------------
def _crop_and_scale(img, res=(224, 224), zoom=0.1):
    in_res = (img.shape[1], img.shape[0])
    r_in  = in_res[0] / in_res[1]
    r_out = res[0]    / res[1]
    if r_in > r_out:
        pad = int(round((in_res[0] - r_out * in_res[1]) / 2))
        img = img[:, pad:-pad]
    if r_in < r_out:
        pad = int(round((in_res[1] - in_res[0] / r_out) / 2))
        img = img[pad:-pad]
    if zoom != 0:
        px = round(int(img.shape[1] * zoom))
        py = round(int(img.shape[0] * zoom))
        img = img[py:-py, px:-px]
    return cv2.resize(img, res, interpolation=cv2.INTER_CUBIC)


def _preprocess_frames(frames_hwc):
    """frames_hwc: (T, H, W, 3) BGR uint8 → (3, 16, 224, 224) tensor."""
    T = len(frames_hwc)
    x = np.zeros((T, VIDEO_SIZE, VIDEO_SIZE, 3), dtype=np.float32)
    for i, f in enumerate(frames_hwc):
        f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if f.shape[-1] == 3 else f
        x[i] = _crop_and_scale(f_rgb.astype(np.float32))
    x = torch.as_tensor(x).permute(3, 0, 1, 2).float()  # (3, T, H, W)
    x = (x - MEAN) / STD
    if x.shape[1] < FRAMES_TAKE:
        reps = math.ceil(FRAMES_TAKE / x.shape[1])
        x = x.repeat(1, reps, 1, 1)
    x = x[:, 0:FRAMES_TAKE:FRAME_STRIDE]   # (3, 16, 224, 224)
    return x


def load_avi(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    if not frames:
        raise ValueError(f"Empty video: {path}")
    return _preprocess_frames(frames)   # (3, 16, 224, 224)


def load_nifti(path):
    arr = nib.load(path).get_fdata()
    arr = np.clip(arr, 0, 255).astype(np.uint8)  # (H, W, T)
    T = arr.shape[2]
    frames = []
    for t in range(T):
        f = arr[:, :, t]
        f_rgb = np.stack([f, f, f], axis=-1)
        frames.append(f_rgb)
    return _preprocess_frames(frames)   # (3, 16, 224, 224)


# ---- dataset (one clip per video during training) -------------------------
class DynamicDataset(torch.utils.data.Dataset):
    def __init__(self, split="TRAIN"):
        df = pd.read_csv(os.path.join(DYNAMIC_ROOT, "FileList.csv"))
        df = df[df["Split"].str.upper() == split].reset_index(drop=True)
        self.paths, self.efs = [], []
        for i in range(len(df)):
            fn = df["FileName"].iloc[i]
            if not str(fn).endswith(".avi"): fn = fn + ".avi"
            self.paths.append(os.path.join(DYNAMIC_ROOT, "Videos", fn))
            self.efs.append(float(df["EF"].iloc[i]))

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        try:
            x = load_avi(self.paths[idx])
        except Exception:
            x = torch.zeros(3, CLIP_LEN, VIDEO_SIZE, VIDEO_SIZE)
        return x, torch.tensor(self.efs[idx], dtype=torch.float32)


# ---- model ---------------------------------------------------------------
def build_probe(device):
    backbone = torchvision.models.video.mvit_v2_s()
    backbone.head[-1] = torch.nn.Linear(backbone.head[-1].in_features, 512)
    ckpt = torch.load(WEIGHTS_PATH, map_location="cpu")
    backbone.load_state_dict(ckpt)
    print("  EchoPrime backbone loaded")

    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()

    head = torch.nn.Linear(512, 1)
    head.bias.data[0] = 55.8   # init to Dynamic train mean EF

    backbone.to(device); head.to(device)
    return backbone, head


# ---- training ------------------------------------------------------------
def train(backbone, head, device, epochs=25, lr=1e-3, wd=1e-4, batch=32):
    os.makedirs(OUTPUT, exist_ok=True)
    train_ds = DynamicDataset("TRAIN")
    val_ds   = DynamicDataset("VAL")
    train_ld = torch.utils.data.DataLoader(
        train_ds, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
    val_ld   = torch.utils.data.DataLoader(
        val_ds, batch_size=batch, shuffle=False, num_workers=4, pin_memory=True)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.1)

    best_val, best_state = 1e9, None
    log = os.path.join(OUTPUT, "train_log.csv")
    with open(log, "w") as f: f.write("epoch,phase,loss,mae,r2\n")

    for ep in range(epochs):
        head.train()
        tot, ys, yh = 0., [], []
        for x, ef in tqdm.tqdm(train_ld, desc=f"Ep{ep} train", leave=False):
            x, ef = x.to(device), ef.to(device)
            with torch.no_grad():
                feat = backbone(x)
            pred = head(feat).squeeze(1)
            loss = torch.nn.functional.mse_loss(pred, ef)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * x.size(0)
            ys.append(ef.cpu().numpy()); yh.append(pred.detach().cpu().numpy())
        ys, yh = np.concatenate(ys), np.concatenate(yh)
        t_mae = float(np.abs(ys - yh).mean()); t_r2 = float(sklearn.metrics.r2_score(ys, yh))
        t_loss = tot / len(train_ds)
        print(f"Ep {ep:2d} [train] loss={t_loss:.3f} MAE={t_mae:.3f} R²={t_r2:.4f}")

        head.eval()
        tot, ys, yh = 0., [], []
        with torch.no_grad():
            for x, ef in tqdm.tqdm(val_ld, desc=f"Ep{ep} val", leave=False):
                x, ef = x.to(device), ef.to(device)
                feat = backbone(x)
                pred = head(feat).squeeze(1)
                loss = torch.nn.functional.mse_loss(pred, ef)
                tot += loss.item() * x.size(0)
                ys.append(ef.cpu().numpy()); yh.append(pred.cpu().numpy())
        ys, yh = np.concatenate(ys), np.concatenate(yh)
        v_mae = float(np.abs(ys - yh).mean()); v_r2 = float(sklearn.metrics.r2_score(ys, yh))
        v_loss = tot / len(val_ds)
        print(f"Ep {ep:2d} [val]   loss={v_loss:.3f} MAE={v_mae:.3f} R²={v_r2:.4f}")
        with open(log, "a") as f:
            f.write(f"{ep},train,{t_loss:.4f},{t_mae:.4f},{t_r2:.6f}\n")
            f.write(f"{ep},val,{v_loss:.4f},{v_mae:.4f},{v_r2:.6f}\n")

        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            print(f"  → best (val_loss={v_loss:.3f})")
        sch.step()

    head.load_state_dict(best_state)
    torch.save({"head_state": best_state, "val_loss": best_val},
               os.path.join(OUTPUT, "best_head.pt"))
    print(f"\nBest val_loss={best_val:.3f}")
    return head


# ---- evaluation ----------------------------------------------------------
@torch.no_grad()
def eval_dataset(backbone, head, items, loader_fn, device, n_clips=4, desc=""):
    backbone.eval(); head.eval()
    ys, yhats = [], []
    for path, ef in tqdm.tqdm(items, desc=desc):
        try:
            preds = []
            for _ in range(n_clips):
                x = loader_fn(path).unsqueeze(0).to(device)
                feat = backbone(x)
                preds.append(head(feat).item())
            ys.append(float(ef)); yhats.append(float(np.mean(preds)))
        except Exception as e:
            print(f"  skip {path}: {e}"); continue
    ys, yh = np.array(ys), np.array(yhats)
    mae  = float(np.abs(ys - yh).mean())
    rmse = float(np.sqrt(((ys - yh)**2).mean()))
    r2   = float(sklearn.metrics.r2_score(ys, yh)) if len(ys) > 1 else float("nan")
    print(f"  {desc}: n={len(ys)} MAE={mae:.3f} RMSE={rmse:.3f} R²={r2:.4f}")
    print(f"    pred μ={yh.mean():.2f} σ={yh.std():.2f} | gt μ={ys.mean():.2f} σ={ys.std():.2f}")
    return dict(dataset=desc, n=len(ys), mae=mae, rmse=rmse, r2=r2, ys=ys, yh=yh)


def dynamic_items(split="TEST"):
    df = pd.read_csv(os.path.join(DYNAMIC_ROOT, "FileList.csv"))
    df = df[df["Split"].str.upper() == split].reset_index(drop=True)
    out = []
    for i in range(len(df)):
        fn = df["FileName"].iloc[i]
        if not str(fn).endswith(".avi"): fn = fn + ".avi"
        out.append((os.path.join(DYNAMIC_ROOT, "Videos", fn), float(df["EF"].iloc[i])))
    return out


def pediatric_items():
    df = pd.read_csv(os.path.join(PEDIATRIC_ROOT, "FileList.csv"))
    df = df[df["Split"].astype(str) == "9"].reset_index(drop=True)
    return [(os.path.join(PEDIATRIC_ROOT, "Videos", df["FileName"].iloc[i]),
             float(df["EF"].iloc[i])) for i in range(len(df))]


def camus_items():
    df = pd.read_csv(CAMUS_CSV)
    df = df[(df["split"] == "test") & (df["view"] == "4CH")].reset_index(drop=True)
    return [(df["path"].iloc[i], float(df["EF"].iloc[i])) for i in range(len(df))]


# ---- main ----------------------------------------------------------------
def main():
    np.random.seed(0); torch.manual_seed(0)
    device = torch.device("cuda")
    os.makedirs(OUTPUT, exist_ok=True)

    print("Building EchoPrime backbone + fresh linear head")
    backbone, head = build_probe(device)

    print("\nTraining linear head on EchoNet-Dynamic TRAIN")
    head = train(backbone, head, device, epochs=25, lr=1e-3, wd=1e-4, batch=32)

    print("\n--- Zero-shot OOD Evaluation ---")
    targets = [
        ("Dynamic",   dynamic_items(),   load_avi),
        ("Pediatric", pediatric_items(), load_avi),
        ("CAMUS",     camus_items(),     load_nifti),
    ]
    results = []
    for name, items, loader in targets:
        print(f"\n=== {name} ===")
        r = eval_dataset(backbone, head, items, loader, device, n_clips=4, desc=name)
        pd.DataFrame({"GT_EF": r["ys"], "Pred_EF": r["yh"]}).to_csv(
            os.path.join(OUTPUT, f"{name.lower()}_preds.csv"), index=False)
        results.append({k: r[k] for k in ("dataset","n","mae","rmse","r2")})

    print("\n" + "="*50)
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(OUTPUT, "summary.csv"), index=False)
    print(f"Saved to {OUTPUT}/")


if __name__ == "__main__":
    main()
