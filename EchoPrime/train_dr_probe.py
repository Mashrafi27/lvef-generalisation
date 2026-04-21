"""
DR-augmented linear probe on frozen EchoPrime backbone + feature TTA.

Freeze MViT-V2-S backbone (512-d output). Train fresh Linear(512→1) head
on EchoNet-Dynamic WITH domain-randomisation augmentations. Then evaluate
all three feature-space TTA modes: none / mean-shift / whitening.
"""
import math, os, sys, cv2, nibabel as nib, numpy as np, pandas as pd
import sklearn.metrics, torch, torchvision, tqdm

DYNAMIC_ROOT   = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
CAMUS_CSV      = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
WEIGHTS_PATH   = "/home/ahmedaly/Mashrafi/EchoPrime/model_data/weights/echo_prime_encoder.pt"
OUTPUT         = "output_dr_probe"

VIDEO_SIZE   = 224
FRAMES_TAKE  = 32
FRAME_STRIDE = 2        # → 16 frames
CLIP_LEN     = 16
NUM_CLIPS    = 4
MEAN = torch.tensor([29.110628, 28.076836, 29.096405]).reshape(3, 1, 1, 1)
STD  = torch.tensor([47.989223, 46.456997, 47.20083 ]).reshape(3, 1, 1, 1)


# ---- DR augmentation (operates on (3,T,H,W) float32 [0,255]) -----------
def dr_augment(v):
    v = v.copy()
    if np.random.rand() < 0.8:
        g = np.random.uniform(0.5, 2.0)
        v = 255.0 * (np.clip(v, 0, 255) / 255.0) ** g
    if np.random.rand() < 0.8:
        v = v + np.random.uniform(-25, 25)
    if np.random.rand() < 0.8:
        a = np.random.uniform(0.7, 1.3); m = v.mean()
        v = (v - m) * a + m
    if np.random.rand() < 0.5:
        gray = v.mean(axis=0, keepdims=True)
        v = np.broadcast_to(gray, v.shape).copy()
    if np.random.rand() < 0.6:
        s = np.random.uniform(0, 15)
        v = v + np.random.randn(*v.shape).astype(np.float32) * s
    if np.random.rand() < 0.5:
        v = v * (1.0 + np.random.randn(*v.shape).astype(np.float32) * 0.15)
    if np.random.rand() < 0.7:
        c, t, h, w = v.shape
        sh = np.random.uniform(0.85, 1.15); sw = np.random.uniform(0.85, 1.15)
        nh, nw = max(VIDEO_SIZE, int(h*sh)), max(VIDEO_SIZE, int(w*sw))
        out = np.zeros((c, t, nh, nw), np.float32)
        for i in range(t):
            for ch in range(c):
                out[ch, i] = cv2.resize(v[ch, i], (nw, nh))
        top  = np.random.randint(0, nh - VIDEO_SIZE + 1)
        left = np.random.randint(0, nw - VIDEO_SIZE + 1)
        v = out[:, :, top:top+VIDEO_SIZE, left:left+VIDEO_SIZE]
    return np.clip(v, 0, 255).astype(np.float32)


# ---- preprocessing -------------------------------------------------------
def _crop_and_scale(img, res=(224, 224), zoom=0.1):
    in_res = (img.shape[1], img.shape[0])
    r_in = in_res[0] / in_res[1]; r_out = res[0] / res[1]
    if r_in > r_out:
        pad = int(round((in_res[0] - r_out * in_res[1]) / 2))
        img = img[:, pad:-pad]
    if r_in < r_out:
        pad = int(round((in_res[1] - in_res[0] / r_out) / 2))
        img = img[pad:-pad]
    if zoom != 0:
        px = round(int(img.shape[1] * zoom)); py = round(int(img.shape[0] * zoom))
        img = img[py:-py, px:-px]
    return cv2.resize(img, res, interpolation=cv2.INTER_CUBIC)


def _frames_to_tensor(frames_raw):
    """(T,H,W,3) BGR uint8 or float → (3,16,224,224) normalised tensor."""
    T = len(frames_raw)
    x = np.zeros((T, VIDEO_SIZE, VIDEO_SIZE, 3), dtype=np.float32)
    for i, f in enumerate(frames_raw):
        f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if f.ndim==3 and f.shape[2]==3 else f
        x[i] = _crop_and_scale(f_rgb.astype(np.float32))
    x = torch.as_tensor(x).permute(3, 0, 1, 2).float()  # (3,T,H,W)
    x = (x - MEAN.squeeze(-1).squeeze(-1).unsqueeze(-1).unsqueeze(-1)) / \
        STD.squeeze(-1).squeeze(-1).unsqueeze(-1).unsqueeze(-1)
    if x.shape[1] < FRAMES_TAKE:
        reps = math.ceil(FRAMES_TAKE / x.shape[1])
        x = x.repeat(1, reps, 1, 1)
    return x[:, 0:FRAMES_TAKE:FRAME_STRIDE]   # (3,16,224,224)


def _normalise_tensor(v_raw):
    """v_raw: (3,T,H,W) float [0,255] → (3,16,224,224) normalised."""
    # convert to (T,H,W,3) BGR-like for _frames_to_tensor
    t = v_raw.shape[1]
    frames = [v_raw[:, i].transpose(1, 2, 0) for i in range(t)]  # list of (H,W,3)
    return _frames_to_tensor(frames)


def load_avi_raw(path):
    cap = cv2.VideoCapture(path); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    if not frames: raise ValueError(f"Empty: {path}")
    return np.stack(frames)   # (T,H,W,3) BGR uint8


def load_nifti_raw(path):
    arr = nib.load(path).get_fdata()
    arr = np.clip(arr, 0, 255).astype(np.uint8)  # (H,W,T)
    frames = []
    for t in range(arr.shape[2]):
        f = arr[:, :, t]
        frames.append(np.stack([f, f, f], axis=-1))  # (H,W,3)
    return np.stack(frames)   # (T,H,W,3)


def frames_to_clip_raw(frames_hwc3):
    """(T,H,W,3) BGR uint8 → (3,T,224,224) float [0,255] (for DR aug)."""
    T = len(frames_hwc3)
    out = np.zeros((3, T, VIDEO_SIZE, VIDEO_SIZE), np.float32)
    for i, f in enumerate(frames_hwc3):
        f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32)
        out[:, i] = _crop_and_scale(f_rgb).transpose(2, 0, 1)
    return out


# ---- dataset -------------------------------------------------------------
class DynamicDataset(torch.utils.data.Dataset):
    def __init__(self, split="TRAIN", augment=False):
        df = pd.read_csv(os.path.join(DYNAMIC_ROOT, "FileList.csv"))
        df = df[df["Split"].str.upper() == split].reset_index(drop=True)
        self.paths, self.efs, self.augment = [], [], augment
        for i in range(len(df)):
            fn = df["FileName"].iloc[i]
            if not str(fn).endswith(".avi"): fn = fn + ".avi"
            self.paths.append(os.path.join(DYNAMIC_ROOT, "Videos", fn))
            self.efs.append(float(df["EF"].iloc[i]))

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        try:
            frames = load_avi_raw(self.paths[idx])
        except Exception:
            return torch.zeros(3, CLIP_LEN, VIDEO_SIZE, VIDEO_SIZE), \
                   torch.tensor(self.efs[idx], dtype=torch.float32)
        if self.augment:
            v_raw = frames_to_clip_raw(frames)   # (3,T,224,224) [0,255]
            v_raw = dr_augment(v_raw)
            # re-normalise after augmentation using EchoPrime MEAN/STD
            v_t = torch.from_numpy(v_raw).float()  # (3,T,224,224)
            v_t = (v_t - MEAN) / STD
            # sample 16 frames
            T = v_t.shape[1]
            if T < FRAMES_TAKE:
                reps = math.ceil(FRAMES_TAKE / T); v_t = v_t.repeat(1, reps, 1, 1)
            x = v_t[:, 0:FRAMES_TAKE:FRAME_STRIDE]
        else:
            x = _frames_to_tensor(frames)
        return x, torch.tensor(self.efs[idx], dtype=torch.float32)


# ---- model ---------------------------------------------------------------
def build_probe(device):
    backbone = torchvision.models.video.mvit_v2_s()
    backbone.head[-1] = torch.nn.Linear(backbone.head[-1].in_features, 512)
    ckpt = torch.load(WEIGHTS_PATH, map_location="cpu")
    backbone.load_state_dict(ckpt)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()
    head = torch.nn.Linear(512, 1)
    head.bias.data[0] = 55.8
    backbone.to(device); head.to(device)
    print("  EchoPrime backbone loaded, encoder_dim=512")
    return backbone, head


# ---- training ------------------------------------------------------------
def train(backbone, head, device, epochs=25, lr=1e-3, wd=1e-4, batch=32):
    os.makedirs(OUTPUT, exist_ok=True)
    train_ds = DynamicDataset("TRAIN", augment=True)
    val_ds   = DynamicDataset("VAL",   augment=False)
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
        tot, ys, yh_l = 0., [], []
        for x, ef in tqdm.tqdm(train_ld, desc=f"Ep{ep} train", leave=False):
            x, ef = x.to(device), ef.to(device)
            with torch.no_grad():
                feat = backbone(x)
            pred = head(feat).squeeze(1)
            loss = torch.nn.functional.mse_loss(pred, ef)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * x.size(0)
            ys.append(ef.cpu().numpy()); yh_l.append(pred.detach().cpu().numpy())
        ys_a = np.concatenate(ys); yh_a = np.concatenate(yh_l)
        t_mae = float(np.abs(ys_a - yh_a).mean())
        t_r2  = float(sklearn.metrics.r2_score(ys_a, yh_a))
        print(f"Ep {ep:2d} [train] loss={tot/len(train_ds):.3f} MAE={t_mae:.3f} R²={t_r2:.4f}")

        head.eval(); tot, ys, yh_l = 0., [], []
        with torch.no_grad():
            for x, ef in tqdm.tqdm(val_ld, desc=f"Ep{ep} val", leave=False):
                x, ef = x.to(device), ef.to(device)
                feat = backbone(x); pred = head(feat).squeeze(1)
                loss = torch.nn.functional.mse_loss(pred, ef)
                tot += loss.item() * x.size(0)
                ys.append(ef.cpu().numpy()); yh_l.append(pred.cpu().numpy())
        ys_a = np.concatenate(ys); yh_a = np.concatenate(yh_l)
        v_mae = float(np.abs(ys_a - yh_a).mean())
        v_r2  = float(sklearn.metrics.r2_score(ys_a, yh_a))
        v_loss = tot / len(val_ds)
        print(f"Ep {ep:2d} [val]   loss={v_loss:.3f} MAE={v_mae:.3f} R²={v_r2:.4f}")
        with open(log, "a") as f:
            f.write(f"{ep},train,{tot/len(train_ds):.4f},{t_mae:.4f},{t_r2:.6f}\n")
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


# ---- feature TTA ---------------------------------------------------------
def matrix_isqrt(M, eps=1e-3):
    w, V = np.linalg.eigh(M); w = np.clip(w, eps, None)
    return (V * (w**-0.5)) @ V.T

def matrix_sqrt(M, eps=1e-3):
    w, V = np.linalg.eigh(M); w = np.clip(w, eps, None)
    return (V * (w**0.5)) @ V.T


@torch.no_grad()
def collect_feats(backbone, items, loader_fn, device, n_clips=2):
    feats = []
    for path, _ in tqdm.tqdm(items, desc="feat-collect", leave=False):
        try:
            frames = loader_fn(path)
        except Exception:
            continue
        for _ in range(n_clips):
            x = _frames_to_tensor(frames).unsqueeze(0).to(device)
            feats.append(backbone(x).cpu())
    return torch.cat(feats, 0).numpy()


@torch.no_grad()
def eval_with_tta(backbone, head, items, loader_fn, device, n_clips,
                  mode, mu_s=None, mu_t=None, A=None, desc=""):
    W = head.weight.detach().cpu().numpy()
    b = head.bias.detach().cpu().numpy()
    ys, yhats = [], []
    for path, ef in tqdm.tqdm(items, desc=f"{desc}/{mode}", leave=False):
        try:
            frames = loader_fn(path)
        except Exception:
            continue
        preds = []
        for _ in range(n_clips):
            x = _frames_to_tensor(frames).unsqueeze(0).to(device)
            f = backbone(x).cpu().numpy()
            if mode == "none":
                p = (f @ W.T + b).squeeze()
            elif mode == "mean":
                f2 = f - mu_t[None] + mu_s[None]
                p = (f2 @ W.T + b).squeeze()
            elif mode == "whiten":
                f2 = (f - mu_t[None]) @ A.T + mu_s[None]
                p = (f2 @ W.T + b).squeeze()
            preds.append(float(p))
        ys.append(float(ef)); yhats.append(float(np.mean(preds)))
    ys, yh = np.array(ys), np.array(yhats)
    mae  = float(np.abs(ys - yh).mean())
    rmse = float(np.sqrt(((ys - yh)**2).mean()))
    r2   = float(sklearn.metrics.r2_score(ys, yh)) if len(ys) > 1 else float("nan")
    print(f"  {desc} [{mode}]  MAE={mae:.3f} RMSE={rmse:.3f} R²={r2:.4f}")
    print(f"    pred μ={yh.mean():.2f} σ={yh.std():.2f} | gt μ={ys.mean():.2f}")
    return dict(dataset=desc, mode=mode, n=len(ys), mae=mae, rmse=rmse, r2=r2,
                ys=ys, yh=yh)


# ---- item lists ----------------------------------------------------------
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

    print("Building EchoPrime backbone + fresh linear head (DR probe)")
    backbone, head = build_probe(device)

    print("\nTraining DR-augmented linear head on EchoNet-Dynamic TRAIN")
    head = train(backbone, head, device, epochs=25, lr=1e-3, wd=1e-4, batch=32)
    head.eval()

    # source stats from Dynamic VAL
    print("\nCollecting source feature stats from Dynamic VAL")
    val_items = dynamic_items("VAL")[:200]
    F_s = collect_feats(backbone, val_items, load_avi_raw, device, n_clips=2)
    mu_s = F_s.mean(0)
    cov_s = ((F_s - mu_s).T @ (F_s - mu_s)) / (F_s.shape[0] - 1)
    print(f"  Source feats {F_s.shape}")

    targets = [
        ("Dynamic",   dynamic_items(),   load_avi_raw),
        ("Pediatric", pediatric_items(), load_avi_raw),
        ("CAMUS",     camus_items(),     load_nifti_raw),
    ]

    all_results = []
    for name, items, loader in targets:
        print(f"\n=== {name} ===")
        F_t = collect_feats(backbone, items, loader, device, n_clips=2)
        mu_t = F_t.mean(0)
        cov_t = ((F_t - mu_t).T @ (F_t - mu_t)) / (F_t.shape[0] - 1)
        A = matrix_sqrt(cov_s) @ matrix_isqrt(cov_t)
        print(f"  Target feats {F_t.shape}")

        for mode in ["none", "mean", "whiten"]:
            np.random.seed(0)
            r = eval_with_tta(backbone, head, items, loader, device,
                              n_clips=NUM_CLIPS, mode=mode,
                              mu_s=mu_s, mu_t=mu_t, A=A, desc=name)
            all_results.append(r)
            pd.DataFrame({"GT_EF": r["ys"], "Pred_EF": r["yh"]}).to_csv(
                os.path.join(OUTPUT, f"{name.lower()}_{mode}_preds.csv"), index=False)

    print("\n" + "="*60)
    rows = [{k: r[k] for k in ("dataset","mode","n","mae","rmse","r2")} for r in all_results]
    df_res = pd.DataFrame(rows)
    print(df_res.to_string(index=False))
    df_res.to_csv(os.path.join(OUTPUT, "summary.csv"), index=False)
    print(f"Saved to {OUTPUT}/")


if __name__ == "__main__":
    main()
