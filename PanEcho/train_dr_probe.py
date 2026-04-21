"""
DR-augmented linear probe on frozen PanEcho backbone.

Same as train_linear_probe.py but training clips are augmented with the same
domain-randomisation (DR) augmentations used in EchoCoTr DR retraining:
  gamma, brightness, contrast, grayscale, Gaussian noise, speckle, spatial crop.

Augmentations are applied in [0,255] float space BEFORE ImageNet normalisation.
Backbone is frozen; only Linear(768→1) head is trained.
"""
import math, os, sys, cv2, nibabel as nib, numpy as np, pandas as pd
import sklearn.metrics, torch, tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import FrameTransformer

DYNAMIC_ROOT   = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
CAMUS_CSV      = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
WEIGHTS_PATH   = "/home/ahmedaly/.cache/torch/hub/checkpoints/panecho.pt"
OUTPUT         = "output_dr_probe"

CLIP_LEN   = 16
NUM_CLIPS  = 4
IMAGE_SIZE = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)


# ---- DR augmentation (operates on (3,T,H,W) float in [0,255]) -----------
def dr_augment(v):
    v = v.copy()
    # gamma
    if np.random.rand() < 0.8:
        g = np.random.uniform(0.5, 2.0)
        v = 255.0 * (np.clip(v, 0, 255) / 255.0) ** g
    # brightness
    if np.random.rand() < 0.8:
        v = v + np.random.uniform(-25, 25)
    # contrast
    if np.random.rand() < 0.8:
        a = np.random.uniform(0.7, 1.3)
        m = v.mean()
        v = (v - m) * a + m
    # grayscale (simulates CAMUS single-channel)
    if np.random.rand() < 0.5:
        gray = v.mean(axis=0, keepdims=True)
        v = np.broadcast_to(gray, v.shape).copy()
    # Gaussian noise
    if np.random.rand() < 0.6:
        s = np.random.uniform(0, 15)
        v = v + np.random.randn(*v.shape).astype(np.float32) * s
    # speckle
    if np.random.rand() < 0.5:
        v = v * (1.0 + np.random.randn(*v.shape).astype(np.float32) * 0.15)
    # spatial resize+crop
    if np.random.rand() < 0.7:
        c, t, h, w = v.shape
        sh = np.random.uniform(0.85, 1.15)
        sw = np.random.uniform(0.85, 1.15)
        nh, nw = max(IMAGE_SIZE, int(h * sh)), max(IMAGE_SIZE, int(w * sw))
        out = np.zeros((c, t, nh, nw), np.float32)
        for i in range(t):
            for ch in range(c):
                out[ch, i] = cv2.resize(v[ch, i], (nw, nh))
        top = np.random.randint(0, nh - IMAGE_SIZE + 1)
        left = np.random.randint(0, nw - IMAGE_SIZE + 1)
        v = out[:, :, top:top+IMAGE_SIZE, left:left+IMAGE_SIZE]
    return np.clip(v, 0, 255).astype(np.float32)


# ---- video loaders -------------------------------------------------------
def _normalise(v_float):
    """(3,T,H,W) float [0,255] → (3,T,224,224) ImageNet-normalised tensor."""
    v = torch.from_numpy(v_float / 255.0).float()   # (3,T,H,W) in [0,1]
    # center-crop to IMAGE_SIZE if spatial dims differ
    h, w = v.shape[2], v.shape[3]
    if h != IMAGE_SIZE or w != IMAGE_SIZE:
        top  = (h - IMAGE_SIZE) // 2
        left = (w - IMAGE_SIZE) // 2
        v = v[:, :, top:top+IMAGE_SIZE, left:left+IMAGE_SIZE]
    v = (v - IMAGENET_MEAN.unsqueeze(1)) / IMAGENET_STD.unsqueeze(1)
    return v


def load_avi_raw(path, clip_len=CLIP_LEN):
    """Load random clip → (3,T,H,W) float32 [0,255] at 256×256."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = 0 if n < clip_len else np.random.randint(0, n - clip_len + 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start - 1))
    frames, last = [], np.zeros((256, 256, 3), np.uint8)
    for _ in range(clip_len):
        ok, f = cap.read()
        if ok:
            f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            f = cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)
            last = f
        frames.append(last.copy())
    cap.release()
    v = np.stack(frames).astype(np.float32).transpose(3, 0, 1, 2)  # (3,T,256,256)
    return v


def load_nifti_raw(path, clip_len=CLIP_LEN, n_clips=NUM_CLIPS):
    arr = nib.load(path).get_fdata()
    arr = np.clip(arr, 0, 255).astype(np.float32)  # (H,W,T)
    T = arr.shape[2]
    frames = []
    for t in range(T):
        f = arr[:, :, t]
        f = cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)
        frames.append(np.stack([f, f, f], axis=-1))
    clips = []
    for _ in range(n_clips):
        if T < clip_len:
            idxs = (list(range(T)) * math.ceil(clip_len / T))[:clip_len]
        else:
            start = np.random.randint(0, T - clip_len + 1)
            idxs = list(range(start, start + clip_len))
        v = np.stack([frames[i] for i in idxs]).astype(np.float32).transpose(3, 0, 1, 2)
        clips.append(v)
    return clips  # list of (3,T,256,256)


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
        v = load_avi_raw(self.paths[idx])       # (3,T,256,256) [0,255]
        if self.augment:
            v = dr_augment(v)
        return _normalise(v), torch.tensor(self.efs[idx], dtype=torch.float32)


# ---- model ---------------------------------------------------------------
def build_probe(device):
    backbone = FrameTransformer(
        arch="convnext_tiny", n_heads=8, n_layers=4,
        transformer_dropout=0., pooling="mean", clip_len=CLIP_LEN)
    weights = torch.load(WEIGHTS_PATH, map_location="cpu")["weights"]
    enc_weights = {k[len("encoder."):]: v for k, v in weights.items()
                   if k.startswith("encoder.")}
    msg = backbone.load_state_dict(enc_weights, strict=False)
    print(f"  Backbone: missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()
    encoder_dim = backbone.encoder.n_features  # 768
    head = torch.nn.Linear(encoder_dim, 1)
    head.bias.data[0] = 55.8
    backbone.to(device); head.to(device)
    print(f"  encoder_dim={encoder_dim}")
    return backbone, head


# ---- training ------------------------------------------------------------
def train(backbone, head, device, epochs=25, lr=1e-3, wd=1e-4, batch=64):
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
                feat = backbone(x)
                pred = head(feat).squeeze(1)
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


# ---- feature-space TTA ---------------------------------------------------
class FeatureHook:
    def __init__(self, module):
        self._feat = None
        self._handle = module.register_forward_hook(
            lambda m, inp, out: setattr(self, '_feat', out.detach()))

    def feat(self): return self._feat
    def close(self): self._handle.remove()


@torch.no_grad()
def collect_feats(backbone, items, loader_fn, device, n_clips=2):
    feats = []
    for path, _ in tqdm.tqdm(items, desc="feat-collect", leave=False):
        try:
            clips = loader_fn(path, n_clips)
        except Exception:
            continue
        for v in clips:
            x = _normalise(v).unsqueeze(0).to(device)
            f = backbone(x)
            feats.append(f.cpu())
    return torch.cat(feats, 0).numpy()  # (N, D)


@torch.no_grad()
def eval_with_tta(backbone, head, items, loader_fn, device, n_clips,
                  mode, mu_s=None, mu_t=None, A=None, desc=""):
    W = head.weight.detach().cpu().numpy()   # (1, D)
    b = head.bias.detach().cpu().numpy()     # (1,)
    ys, yhats = [], []
    for path, ef in tqdm.tqdm(items, desc=f"{desc}/{mode}", leave=False):
        try:
            clips = loader_fn(path, n_clips)
        except Exception:
            continue
        preds = []
        for v in clips:
            x = _normalise(v).unsqueeze(0).to(device)
            f = backbone(x).cpu().numpy()    # (1, D)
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
    print(f"  {desc} [{mode}]  n={len(ys)} MAE={mae:.3f} RMSE={rmse:.3f} R²={r2:.4f}")
    print(f"    pred μ={yh.mean():.2f} σ={yh.std():.2f} | gt μ={ys.mean():.2f}")
    return dict(dataset=desc, mode=mode, n=len(ys), mae=mae, rmse=rmse, r2=r2,
                ys=ys, yh=yh)


def matrix_isqrt(M, eps=1e-3):
    w, V = np.linalg.eigh(M); w = np.clip(w, eps, None)
    return (V * (w**-0.5)) @ V.T

def matrix_sqrt(M, eps=1e-3):
    w, V = np.linalg.eigh(M); w = np.clip(w, eps, None)
    return (V * (w**0.5)) @ V.T


# ---- item loaders --------------------------------------------------------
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

def avi_loader(path, n_clips):
    clips = []
    for _ in range(n_clips):
        clips.append(load_avi_raw(path))
    return clips


# ---- main ----------------------------------------------------------------
def main():
    np.random.seed(0); torch.manual_seed(0)
    device = torch.device("cuda")
    os.makedirs(OUTPUT, exist_ok=True)

    print("Building PanEcho backbone + fresh linear head (DR probe)")
    backbone, head = build_probe(device)

    print("\nTraining DR-augmented linear head on EchoNet-Dynamic TRAIN")
    head = train(backbone, head, device, epochs=25, lr=1e-3, wd=1e-4, batch=64)
    head.eval()

    # ---- source stats (Dynamic val, 2 clips per video) -------------------
    print("\nCollecting source feature stats from Dynamic VAL")
    val_items = dynamic_items("VAL")[:200]
    F_s = collect_feats(backbone, val_items, avi_loader, device, n_clips=2)
    mu_s = F_s.mean(0)
    cov_s = ((F_s - mu_s).T @ (F_s - mu_s)) / (F_s.shape[0] - 1)
    print(f"  Source feats {F_s.shape}, mu[:3]={mu_s[:3]}")

    # ---- per-target eval with TTA modes ----------------------------------
    targets = [
        ("Dynamic",   dynamic_items(),   avi_loader),
        ("Pediatric", pediatric_items(), avi_loader),
        ("CAMUS",     camus_items(),     load_nifti_raw),
    ]

    all_results = []
    for name, items, loader in targets:
        print(f"\n=== {name} ===")
        # collect target feature stats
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

    # ---- summary ---------------------------------------------------------
    print("\n" + "="*60)
    rows = [{k: r[k] for k in ("dataset","mode","n","mae","rmse","r2")} for r in all_results]
    df_res = pd.DataFrame(rows)
    print(df_res.to_string(index=False))
    df_res.to_csv(os.path.join(OUTPUT, "summary.csv"), index=False)
    print(f"Saved to {OUTPUT}/")


if __name__ == "__main__":
    main()
