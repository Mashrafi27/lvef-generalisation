"""Eval DR-retrained EchoCoTr on Dynamic / Pediatric / CAMUS using best.pt."""
import math, os, sys
import cv2, nibabel as nib, numpy as np, pandas as pd, sklearn.metrics, torch, tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.uniformer import uniformer_small

DYNAMIC_ROOT   = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
PEDIATRIC_ROOT = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
CAMUS_CSV      = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
OUTPUT         = "output_echocotr_dr"
SIZE = 112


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


def sample_clip(video, frames=36, frequency=4):
    c, t, h, w = video.shape
    need = frames * frequency
    if t < need:
        reps = math.ceil(need / t)
        video = np.concatenate([video] * reps, axis=1)
        t = video.shape[1]
    start = np.random.randint(0, max(1, t - (frames - 1) * frequency))
    idx = start + np.arange(frames) * frequency
    return video[:, idx, :, :]


@torch.no_grad()
def eval_dataset(model, items, loader_fn, mean, std, device, n_clips=10, desc=""):
    model.eval()
    ys, yhats = [], []
    for path, ef in tqdm.tqdm(items, desc=desc):
        try:
            v = loader_fn(path)
        except Exception as e:
            print(f"  skip {path}: {e}"); continue
        v = (v - mean.reshape(3,1,1,1)) / std.reshape(3,1,1,1)
        preds = []
        for _ in range(n_clips):
            clip = sample_clip(v)
            x = torch.from_numpy(clip.astype(np.float32)).unsqueeze(0).to(device)
            preds.append(model(x).item())
        ys.append(float(ef)); yhats.append(float(np.mean(preds)))
        torch.cuda.empty_cache()
    ys, yh = np.array(ys), np.array(yhats)
    mae  = float(np.abs(ys - yh).mean())
    rmse = float(np.sqrt(((ys - yh)**2).mean()))
    r2   = float(sklearn.metrics.r2_score(ys, yh)) if len(ys) > 1 else float("nan")
    print(f"  {desc}: n={len(ys)}  MAE={mae:.3f}  RMSE={rmse:.3f}  R²={r2:.4f}")
    print(f"    pred μ={yh.mean():.2f} σ={yh.std():.2f} | gt μ={ys.mean():.2f} σ={ys.std():.2f}")
    return dict(dataset=desc, n=len(ys), mae=mae, rmse=rmse, r2=r2, ys=ys, yh=yh)


def dynamic_items():
    df = pd.read_csv(os.path.join(DYNAMIC_ROOT, "FileList.csv"))
    df = df[df["Split"].str.upper() == "TEST"].reset_index(drop=True)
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


def main():
    np.random.seed(0); torch.manual_seed(0)
    device = torch.device("cuda")

    st = torch.load(os.path.join(OUTPUT, "best.pt"), map_location="cpu")
    mean = st["mean"]; std = st["std"]
    print(f"Loaded best.pt  epoch={st['epoch']}  val_loss={st['loss']:.4f}")

    model = uniformer_small()
    model.head = torch.nn.Linear(model.head.in_features, 1)
    model.head.bias.data[0] = 55.6
    model.load_state_dict(st["state_dict"])
    model.to(device).eval()

    targets = [
        ("Dynamic",   dynamic_items(),   load_avi),
        ("Pediatric", pediatric_items(), load_avi),
        ("CAMUS",     camus_items(),     load_nifti),
    ]

    results = []
    for name, items, loader in targets:
        print(f"\n=== {name} ===")
        r = eval_dataset(model, items, loader, mean, std, device, n_clips=10, desc=name)
        pd.DataFrame({"GT_EF": r["ys"], "Pred_EF": r["yh"]}).to_csv(
            os.path.join(OUTPUT, f"{name.lower()}_preds.csv"), index=False)
        results.append({k: r[k] for k in ("dataset","n","mae","rmse","r2")})

    print("\n" + "="*50)
    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))
    df_res.to_csv(os.path.join(OUTPUT, "summary.csv"), index=False)
    print(f"\nSaved to {OUTPUT}/")


if __name__ == "__main__":
    main()
