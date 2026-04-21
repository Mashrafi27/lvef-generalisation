"""Zero-shot TTA eval for EchoCoTr on EchoNet-Dynamic / Pediatric / CAMUS.

Modes:
  none     baseline
  mean     target->source mean shift on penultimate features
  whiten   full Sigma_s^{1/2} Sigma_t^{-1/2} affine on penultimate features
  bn       BatchNorm3d uses per-clip-batch target stats at test time

Source statistics (mu_s, Sigma_s) are computed once on EchoNet-Dynamic val.
"""
import math, os, sys, torch, numpy as np, pandas as pd, nibabel as nib, cv2
import sklearn.metrics, tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.uniformer import uniformer_small

DYNAMIC_ROOT = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic"
PED_ROOT     = "/data/ahmedaly/public/EchoNet_Pediatric/EchoNet_Pediatric/A4C"
CAMUS_CSV    = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
OUTPUT       = "output_echocotr"

FRAMES, FREQ, N_CLIPS = 36, 4, 10
SIZE = 112


# ---------- video loaders ----------
def load_avi(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    v = np.zeros((n, h, w, 3), np.uint8)
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            break
        v[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    return v.transpose(3, 0, 1, 2).astype(np.float32)  # (3, T, H, W)


def load_nifti(path):
    arr = nib.load(path).get_fdata()
    arr = np.clip(arr, 0, 255).astype(np.float32)
    fs = [cv2.resize(arr[:, :, t], (SIZE, SIZE)) for t in range(arr.shape[2])]
    arr = np.stack(fs, axis=0)                     # (T, H, W)
    return np.stack([arr, arr, arr], axis=0)       # (3, T, H, W)


def sample_clip(video):
    c, t, h, w = video.shape
    needed = FRAMES * FREQ
    if t < needed:
        reps = math.ceil(needed / t)
        video = np.concatenate([video] * reps, axis=1)
        t = video.shape[1]
    start = np.random.randint(0, t - (FRAMES - 1) * FREQ)
    idx = start + np.arange(FRAMES) * FREQ
    return video[:, idx, :, :]


def sample_clips_batch(video, n):
    return np.stack([sample_clip(video) for _ in range(n)], axis=0)  # (n, 3, T, H, W)


# ---------- feature hook ----------
class FeatureExtractor:
    def __init__(self, model):
        self.model = model
        self._feat = None
        # Hook the pooled feature right before head.
        # uniformer.forward: x = forward_features -> flatten(2).mean(-1) -> head
        # We monkey-patch head to capture its input.
        self._orig_head = model.head

        def pre_hook(module, inputs):
            self._feat = inputs[0].detach()

        self._handle = model.head.register_forward_pre_hook(pre_hook)

    def feat(self):
        return self._feat

    def close(self):
        self._handle.remove()


# ---------- build model ----------
def build_model(device):
    model = uniformer_small()
    model.head = torch.nn.Linear(model.head.in_features, 1)
    model.head.bias.data[0] = 55.6
    ckpt = torch.load(os.path.join(OUTPUT, "best.pt"), map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    print(f"  ckpt epoch={ckpt['epoch']}")
    return model


# ---------- source stats ----------
@torch.no_grad()
def compute_source_stats(model, feat_ext, mean, std, device, n_videos=200):
    """Collect pooled features on EchoNet-Dynamic val split."""
    df = pd.read_csv(os.path.join(DYNAMIC_ROOT, "FileList.csv"))
    df = df[df["Split"].str.lower() == "val"].reset_index(drop=True)
    if n_videos is not None:
        df = df.iloc[:n_videos]
    print(f"Source stats: {len(df)} Dynamic val videos")
    feats = []
    for i in tqdm.tqdm(range(len(df)), desc="src-stats"):
        vid = os.path.join(DYNAMIC_ROOT, "Videos",
                           os.path.splitext(df["FileName"].iloc[i])[0] + ".avi")
        v = load_avi(vid)
        v = (v - mean.reshape(3, 1, 1, 1)) / std.reshape(3, 1, 1, 1)
        clips = sample_clips_batch(v, 2)  # 2 clips per src video to diversify
        x = torch.from_numpy(clips).to(device)
        _ = model(x)
        feats.append(feat_ext.feat().cpu())
    F = torch.cat(feats, dim=0).numpy()  # (N, D)
    mu = F.mean(0)
    Fc = F - mu
    cov = (Fc.T @ Fc) / (F.shape[0] - 1)
    print(f"  collected {F.shape}, mu[:3]={mu[:3]}")
    return mu, cov


def matrix_isqrt(M, eps=1e-3):
    """M^{-1/2} via eigendecomp with floor."""
    w, V = np.linalg.eigh(M)
    w = np.clip(w, eps, None)
    return (V * (w ** -0.5)) @ V.T


def matrix_sqrt(M, eps=1e-3):
    w, V = np.linalg.eigh(M)
    w = np.clip(w, eps, None)
    return (V * (w ** 0.5)) @ V.T


# ---------- target eval ----------
@torch.no_grad()
def eval_target(name, items, loader_fn, model, feat_ext, mean, std, device,
                mode, mu_s=None, mu_t=None, A=None, bn_train=False):
    """items: list of (path, ef). loader_fn: path -> (3,T,H,W)."""
    if bn_train:
        # Put BN3d in train() mode (batch stats); everything else eval.
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm3d):
                m.train()
                m.track_running_stats = False
    else:
        model.eval()

    # Need regressor weights for post-hook prediction
    W = model.head.weight.detach().cpu().numpy()  # (1, D)
    b = model.head.bias.detach().cpu().numpy()    # (1,)

    ys, yhats = [], []
    for path, ef in tqdm.tqdm(items, desc=f"{name}/{mode}"):
        try:
            v = loader_fn(path)
        except Exception as e:
            print(f"  skip {path}: {e}")
            continue
        v = (v - mean.reshape(3, 1, 1, 1)) / std.reshape(3, 1, 1, 1)
        clips = sample_clips_batch(v, N_CLIPS)                   # (n, 3, T, H, W)
        x = torch.from_numpy(clips).to(device)
        _ = model(x)                                             # populates feat hook
        f = feat_ext.feat().cpu().numpy()                        # (n, D)

        if mode == "none" or mode == "bn":
            pred = (f @ W.T + b).squeeze(-1)
        elif mode == "mean":
            f2 = f - mu_t[None, :] + mu_s[None, :]
            pred = (f2 @ W.T + b).squeeze(-1)
        elif mode == "whiten":
            f2 = (f - mu_t[None, :]) @ A.T + mu_s[None, :]
            pred = (f2 @ W.T + b).squeeze(-1)
        else:
            raise ValueError(mode)

        ys.append(ef)
        yhats.append(float(pred.mean()))
        torch.cuda.empty_cache()

    # Restore eval mode if we toggled BN
    if bn_train:
        model.eval()

    ys, yhats = np.array(ys), np.array(yhats)
    mae = np.abs(ys - yhats).mean()
    rmse = np.sqrt(((ys - yhats) ** 2).mean())
    r2 = sklearn.metrics.r2_score(ys, yhats) if len(ys) > 1 else float("nan")
    print(f"  {name} [{mode}] n={len(ys)}  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")
    return dict(dataset=name, mode=mode, n=len(ys), mae=mae, rmse=rmse, r2=r2)


# ---------- target item builders ----------
def dynamic_test_items():
    df = pd.read_csv(os.path.join(DYNAMIC_ROOT, "FileList.csv"))
    df = df[df["Split"].str.lower() == "test"].reset_index(drop=True)
    return [(os.path.join(DYNAMIC_ROOT, "Videos",
             os.path.splitext(df["FileName"].iloc[i])[0] + ".avi"),
             float(df["EF"].iloc[i])) for i in range(len(df))]


def pediatric_items():
    # Use pre-existing pediatric CSV convention
    fl = os.path.join(PED_ROOT, "FileList.csv")
    df = pd.read_csv(fl)
    df = df[df["Split"].astype(str) == "9"].reset_index(drop=True)
    return [(os.path.join(PED_ROOT, "Videos",
             os.path.splitext(df["FileName"].iloc[i])[0] + ".avi"),
             float(df["EF"].iloc[i])) for i in range(len(df))]


def camus_items():
    df = pd.read_csv(CAMUS_CSV)
    df = df[(df["split"] == "test") & (df["view"] == "4CH")].reset_index(drop=True)
    return [(df["path"].iloc[i], float(df["EF"].iloc[i])) for i in range(len(df))]


# ---------- main ----------
def main():
    mean = np.load(os.path.join(OUTPUT, "mean.npy"))
    std  = np.load(os.path.join(OUTPUT, "std.npy"))
    device = torch.device("cuda:0")
    np.random.seed(0); torch.manual_seed(0)

    print("Building model")
    model = build_model(device)
    fx = FeatureExtractor(model)

    print("\nCollecting source stats on Dynamic val")
    mu_s, cov_s = compute_source_stats(model, fx, mean, std, device, n_videos=200)

    targets = [
        ("Pediatric", pediatric_items(), load_avi),
        ("CAMUS",     camus_items(),     load_nifti),
    ]

    results = []

    # Pre-compute target covariance per dataset for whitening.
    # For simplicity: two passes per dataset (one to collect target cov, one to apply).
    for name, items, loader in targets:
        print(f"\n=== {name} ===")
        # target cov pass FIRST (need global mu_t, cov_t)
        print(f"[{name}] collecting target feature stats")
        tfeats = []
        for path, _ in tqdm.tqdm(items, desc=f"{name}-tgtcov"):
            try:
                v = loader(path)
            except Exception:
                continue
            v = (v - mean.reshape(3,1,1,1)) / std.reshape(3,1,1,1)
            clips = sample_clips_batch(v, 2)
            x = torch.from_numpy(clips).to(device)
            with torch.no_grad():
                _ = model(x)
            tfeats.append(fx.feat().cpu())
        Ft = torch.cat(tfeats, 0).numpy()
        mu_t = Ft.mean(0)
        Ftc = Ft - mu_t
        cov_t = (Ftc.T @ Ftc) / (Ft.shape[0] - 1)
        A = matrix_sqrt(cov_s) @ matrix_isqrt(cov_t)
        print(f"  target feats {Ft.shape}, mu_t[:3]={mu_t[:3]}")

        # baseline
        np.random.seed(0)
        results.append(eval_target(name, items, loader, model, fx,
                                   mean, std, device, "none"))
        # mean shift (global)
        np.random.seed(0)
        results.append(eval_target(name, items, loader, model, fx,
                                   mean, std, device, "mean",
                                   mu_s=mu_s, mu_t=mu_t))
        # full whitening (global)
        np.random.seed(0)
        results.append(eval_target(name, items, loader, model, fx,
                                   mean, std, device, "whiten",
                                   mu_s=mu_s, mu_t=mu_t, A=A))

        # BN train-mode adaptation
        np.random.seed(0)
        results.append(eval_target(name, items, loader, model, fx,
                                   mean, std, device, "bn", bn_train=True))
        # restore running stats tracking for next dataset
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm3d):
                m.track_running_stats = True
        model.eval()

    print("\n" + "=" * 60)
    print(pd.DataFrame(results).to_string(index=False))
    pd.DataFrame(results).to_csv(
        os.path.join(OUTPUT, "tta_results.csv"), index=False)
    print(f"\nSaved {OUTPUT}/tta_results.csv")


if __name__ == "__main__":
    main()
