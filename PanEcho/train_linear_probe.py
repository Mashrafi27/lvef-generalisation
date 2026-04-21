"""
Linear probe on PanEcho backbone for LVEF regression.

Freeze the pretrained FrameTransformer backbone (ConvNeXt-Tiny + 4-layer Transformer),
train only a fresh Linear(768→1) head on EchoNet-Dynamic TRAIN split.
Evaluate zero-shot on Dynamic TEST / Pediatric fold-9 / CAMUS 4CH.

This tests whether the FM representations already encode EF signal that
generalises OOD, independent of the original multi-task head calibration.
"""
import math, os, sys, cv2, nibabel as nib, numpy as np, pandas as pd
import sklearn.metrics, torch, tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import FrameTransformer

DYNAMIC_ROOT   = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
CAMUS_CSV      = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
WEIGHTS_PATH   = "/home/ahmedaly/.cache/torch/hub/checkpoints/panecho.pt"
OUTPUT         = "output_probe"

CLIP_LEN  = 16
NUM_CLIPS = 4        # for eval averaging
IMAGE_SIZE = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)


# ---- video loaders -------------------------------------------------------
def _proc_frame(f_bgr):
    """BGR uint8 (H,W,3) → normalized float (3,224,224)."""
    f = cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB)
    f = cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0  # (3, 256, 256)
    # center crop 224
    top = (256 - IMAGE_SIZE) // 2
    t = t[:, top:top+IMAGE_SIZE, top:top+IMAGE_SIZE]           # (3, 224, 224)
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def load_avi_clip(path, clip_len=CLIP_LEN, augment=False):
    """Load one random clip → (3, clip_len, 224, 224) tensor."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = 0 if n < clip_len else np.random.randint(0, n - clip_len + 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start - 1))
    frames, last = [], np.zeros((256, 256, 3), np.uint8)
    for _ in range(clip_len):
        ok, f = cap.read()
        if ok:
            last = f
        frames.append(_proc_frame(last))
    cap.release()
    return torch.stack(frames, dim=1)   # (3, T, 224, 224)


def load_nifti_clips(path, n_clips=NUM_CLIPS):
    """Load CAMUS NIfTI → n_clips tensors of shape (3, clip_len, 224, 224)."""
    arr = nib.load(path).get_fdata()
    arr = np.clip(arr, 0, 255).astype(np.uint8)  # (H, W, T)
    T = arr.shape[2]
    frames = []
    for t in range(T):
        f = arr[:, :, t]
        f = cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)
        f_bgr = np.stack([f, f, f], axis=-1)   # gray→3ch; treat as BGR (same)
        frames.append(_proc_frame(f_bgr))       # (3, 224, 224)
    clips = []
    for _ in range(n_clips):
        if T < CLIP_LEN:
            idxs = (list(range(T)) * math.ceil(CLIP_LEN / T))[:CLIP_LEN]
        else:
            start = np.random.randint(0, T - CLIP_LEN + 1)
            idxs = list(range(start, start + CLIP_LEN))
        clips.append(torch.stack([frames[i] for i in idxs], dim=1))  # (3, T, 224, 224)
    return clips


# ---- dataset -------------------------------------------------------------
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
        v = load_avi_clip(self.paths[idx])  # (3, 16, 224, 224)
        return v, torch.tensor(self.efs[idx], dtype=torch.float32)


# ---- model ---------------------------------------------------------------
def build_probe(device):
    backbone = FrameTransformer(
        arch="convnext_tiny", n_heads=8, n_layers=4,
        transformer_dropout=0., pooling="mean", clip_len=CLIP_LEN
    )
    # Load pretrained backbone weights
    weights = torch.load(WEIGHTS_PATH, map_location="cpu")["weights"]
    # FrameTransformer keys are prefixed "encoder." in MultiTaskModel weights
    enc_weights = {k[len("encoder."):]: v for k, v in weights.items()
                   if k.startswith("encoder.")}
    msg = backbone.load_state_dict(enc_weights, strict=False)
    print(f"  Backbone loaded: missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")

    # Freeze backbone
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()

    encoder_dim = backbone.encoder.n_features  # 768 for convnext_tiny
    head = torch.nn.Linear(encoder_dim, 1)
    head.bias.data[0] = 55.8  # init to Dynamic train mean EF

    model = torch.nn.ModuleDict({"backbone": backbone, "head": head})
    model.to(device)
    print(f"  encoder_dim={encoder_dim}")
    return model


@torch.no_grad()
def extract_feat(backbone, x):
    """x: (B, 3, T, H, W) → (B, D) pooled feature."""
    return backbone(x)   # FrameTransformer returns pooled feature


# ---- training ------------------------------------------------------------
def train(model, device, epochs=25, lr=1e-3, wd=1e-4, batch=64):
    os.makedirs(OUTPUT, exist_ok=True)
    train_ds = DynamicDataset("TRAIN")
    val_ds   = DynamicDataset("VAL")
    train_ld = torch.utils.data.DataLoader(
        train_ds, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
    val_ld   = torch.utils.data.DataLoader(
        val_ds, batch_size=batch, shuffle=False, num_workers=4, pin_memory=True)

    backbone = model["backbone"]
    head     = model["head"]
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.1)

    best_val, best_state = 1e9, None
    log = os.path.join(OUTPUT, "train_log.csv")
    with open(log, "w") as f: f.write("epoch,phase,loss,mae,r2\n")

    for ep in range(epochs):
        # train
        head.train()
        tot, ys, yh = 0., [], []
        for x, ef in tqdm.tqdm(train_ld, desc=f"Ep{ep} train", leave=False):
            x, ef = x.to(device), ef.to(device)
            with torch.no_grad():
                feat = extract_feat(backbone, x)
            pred = head(feat).squeeze(1)
            loss = torch.nn.functional.mse_loss(pred, ef)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * x.size(0)
            ys.append(ef.cpu().numpy()); yh.append(pred.detach().cpu().numpy())
        ys, yh = np.concatenate(ys), np.concatenate(yh)
        t_mae = float(np.abs(ys - yh).mean())
        t_r2  = float(sklearn.metrics.r2_score(ys, yh))
        t_loss = tot / len(train_ds)
        print(f"Ep {ep:2d} [train] loss={t_loss:.3f} MAE={t_mae:.3f} R²={t_r2:.4f}")

        # val
        head.eval()
        tot, ys, yh = 0., [], []
        with torch.no_grad():
            for x, ef in tqdm.tqdm(val_ld, desc=f"Ep{ep} val", leave=False):
                x, ef = x.to(device), ef.to(device)
                feat = extract_feat(backbone, x)
                pred = head(feat).squeeze(1)
                loss = torch.nn.functional.mse_loss(pred, ef)
                tot += loss.item() * x.size(0)
                ys.append(ef.cpu().numpy()); yh.append(pred.cpu().numpy())
        ys, yh = np.concatenate(ys), np.concatenate(yh)
        v_mae = float(np.abs(ys - yh).mean())
        v_r2  = float(sklearn.metrics.r2_score(ys, yh))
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
def eval_dataset(backbone, head, items, loader_fn, device, n_clips=NUM_CLIPS, desc=""):
    backbone.eval(); head.eval()
    ys, yhats = [], []
    for path, ef in tqdm.tqdm(items, desc=desc):
        try:
            clips = loader_fn(path, n_clips)
        except Exception as e:
            print(f"  skip {path}: {e}"); continue
        preds = []
        for clip in clips:
            x = clip.unsqueeze(0).to(device)
            feat = extract_feat(backbone, x)
            preds.append(head(feat).item())
        ys.append(float(ef)); yhats.append(float(np.mean(preds)))
    ys, yh = np.array(ys), np.array(yhats)
    mae  = float(np.abs(ys - yh).mean())
    rmse = float(np.sqrt(((ys - yh)**2).mean()))
    r2   = float(sklearn.metrics.r2_score(ys, yh)) if len(ys) > 1 else float("nan")
    print(f"  {desc}: n={len(ys)} MAE={mae:.3f} RMSE={rmse:.3f} R²={r2:.4f}")
    print(f"    pred μ={yh.mean():.2f} σ={yh.std():.2f} | gt μ={ys.mean():.2f} σ={ys.std():.2f}")
    return dict(dataset=desc, n=len(ys), mae=mae, rmse=rmse, r2=r2, ys=ys, yh=yh)


def avi_loader(path, n_clips):
    return [load_avi_clip(path) for _ in range(n_clips)]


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

    print("Building PanEcho backbone + fresh linear head")
    model = build_probe(device)
    backbone, head = model["backbone"], model["head"]

    print("\nTraining linear head on EchoNet-Dynamic TRAIN")
    head = train(model, device, epochs=25, lr=1e-3, wd=1e-4, batch=64)
    head.eval()

    print("\n--- Zero-shot OOD Evaluation ---")
    targets = [
        ("Dynamic",   dynamic_items(),   avi_loader),
        ("Pediatric", pediatric_items(), avi_loader),
        ("CAMUS",     camus_items(),     load_nifti_clips),
    ]
    results = []
    for name, items, loader in targets:
        print(f"\n=== {name} ===")
        r = eval_dataset(backbone, head, items, loader, device, n_clips=NUM_CLIPS, desc=name)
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
