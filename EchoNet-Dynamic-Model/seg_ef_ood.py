"""Segmentation-based EF on EchoNet-Pediatric + CAMUS.

Loads the EchoNet-Dynamic DeepLabV3-ResNet50 LV segmentation model, runs
per-frame inference, and estimates EF using an area-length volume proxy:
    V(t)   = 8/(3*pi) * A(t)^1.5   (approx, single-view, unitless)
    EDV    = max_t V(t)
    ESV    = min_t V(t)
    EF (%) = 100 * (EDV - ESV) / EDV

This is the standard single-view EchoNet surrogate for segmentation-derived
EF (no biplane, no pixel-to-mm calibration required since areas cancel).

Outputs:
  - preds CSV per dataset with cols GT_EF, Pred_EF
  - MAE / RMSE / R² summary printed
"""
import argparse, os, sys, cv2, nibabel as nib, numpy as np, pandas as pd
import sklearn.metrics, torch, torchvision, tqdm

PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
CAMUS_CSV      = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
WEIGHTS        = "/home/ahmedaly/Mashrafi/EchoNet-Dynamic-Model/weights/deeplabv3_resnet50_random.pt"
MEAN_IMG = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255
STD_IMG  = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255
SIZE = 112  # EchoNet seg was trained at 112


def load_seg_model(device):
    m = torchvision.models.segmentation.deeplabv3_resnet50(
        aux_loss=False, weights=None, weights_backbone=None, num_classes=1)
    ckpt = torch.load(WEIGHTS, map_location="cpu")
    state = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
    m.load_state_dict(state, strict=False)
    m.to(device).eval()
    print(f"  loaded seg weights (epoch={ckpt.get('epoch','?')})")
    return m


def load_avi(path):
    cap = cv2.VideoCapture(path)
    fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(fr).astype(np.float32)        # (T, H, W, 3)


def load_nifti(path):
    arr = nib.load(path).get_fdata()
    arr = np.clip(arr, 0, 255).astype(np.float32)  # (H, W, T)
    T = arr.shape[2]
    out = np.zeros((T, SIZE, SIZE, 3), np.float32)
    for t in range(T):
        f = cv2.resize(arr[:, :, t], (SIZE, SIZE))
        out[t] = np.stack([f, f, f], axis=-1)
    return out


def preprocess(frames):
    # frames: (T, H, W, 3) float in [0,255] @ arbitrary H,W -> (T,3,SIZE,SIZE) normalized
    T = frames.shape[0]
    out = np.empty((T, 3, SIZE, SIZE), dtype=np.float32)
    for t in range(T):
        f = frames[t]
        if f.shape[0] != SIZE or f.shape[1] != SIZE:
            f = cv2.resize(f, (SIZE, SIZE))
        f = (f - MEAN_IMG) / STD_IMG          # (H,W,3)
        out[t] = f.transpose(2, 0, 1)
    return out


@torch.no_grad()
def segment_areas(model, frames, device, batch=32):
    """Return per-frame LV pixel area (int)."""
    x = preprocess(frames)                     # (T,3,H,W)
    T = x.shape[0]
    xt = torch.from_numpy(x).to(device)
    areas = np.zeros(T, np.int64)
    for i in range(0, T, batch):
        out = model(xt[i:i+batch])["out"]      # (b,1,H,W)
        mask = (out[:, 0] > 0).cpu().numpy()   # logit>0
        areas[i:i+batch] = mask.sum(axis=(1, 2))
    return areas


def ef_from_areas(areas, smooth=5, lo_pct=10, hi_pct=90):
    """Area-length volume proxy + percentile clipping for outlier robustness."""
    if len(areas) < 3 or areas.max() == 0:
        return float("nan")
    a = areas.astype(np.float64)
    if smooth > 1 and len(a) >= smooth:
        k = np.ones(smooth) / smooth
        a = np.convolve(a, k, mode="same")
    vol = np.power(np.maximum(a, 1.0), 1.5)
    edv = float(np.percentile(vol, hi_pct))
    esv = float(np.percentile(vol, lo_pct))
    if edv <= 0:
        return float("nan")
    return float(100.0 * (edv - esv) / edv)


def evaluate(name, items, loader_fn, model, device):
    print(f"\n=== {name} (n={len(items)}) ===")
    ys, yhats, skipped = [], [], 0
    for path, ef in tqdm.tqdm(items, desc=name):
        try:
            fr = loader_fn(path)
            areas = segment_areas(model, fr, device)
            pred = ef_from_areas(areas)
        except Exception as e:
            skipped += 1
            continue
        if not np.isfinite(pred):
            skipped += 1
            continue
        ys.append(float(ef)); yhats.append(pred)
    ys, yh = np.array(ys), np.array(yhats)
    mae = np.abs(ys - yh).mean()
    rmse = np.sqrt(((ys - yh) ** 2).mean())
    r2 = sklearn.metrics.r2_score(ys, yh) if len(ys) > 1 else float("nan")
    print(f"  n={len(ys)} skipped={skipped}")
    print(f"  MAE={mae:.3f}  RMSE={rmse:.3f}  R²={r2:.4f}")
    print(f"  pred μ={yh.mean():.2f} σ={yh.std():.2f} | gt μ={ys.mean():.2f} σ={ys.std():.2f}")
    return dict(name=name, n=len(ys), mae=mae, rmse=rmse, r2=r2, ys=ys, yh=yh)


def pediatric_items():
    df = pd.read_csv(os.path.join(PEDIATRIC_ROOT, "FileList.csv"))
    df = df[df["Split"].astype(str) == "9"].reset_index(drop=True)
    return [(os.path.join(PEDIATRIC_ROOT, "Videos", df["FileName"].iloc[i]),
             float(df["EF"].iloc[i])) for i in range(len(df))]


def camus_items():
    df = pd.read_csv(CAMUS_CSV)
    df = df[(df["split"] == "test") & (df["view"] == "4CH")].reset_index(drop=True)
    return [(df["path"].iloc[i], float(df["EF"].iloc[i])) for i in range(len(df))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="seg_ef_results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")

    print("Building DeepLabV3-ResNet50 LV seg")
    model = load_seg_model(device)

    results = []
    for name, items, loader in [
        ("Pediatric", pediatric_items(), load_avi),
        ("CAMUS",     camus_items(),     load_nifti),
    ]:
        r = evaluate(name, items, loader, model, device)
        pd.DataFrame({"GT_EF": r["ys"], "Pred_EF": r["yh"]}).to_csv(
            os.path.join(args.out, f"{name.lower()}_seg_preds.csv"), index=False)
        results.append({k: r[k] for k in ("name","n","mae","rmse","r2")})

    pd.DataFrame(results).to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print("\n" + "=" * 50)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
