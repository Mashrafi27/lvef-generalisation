"""
Few-shot CAMUS adaptation for PanEcho DR-probe.

Protocol:
  - Backbone: frozen PanEcho (ConvNeXt-Tiny + Transformer)
  - Starting head: best DR-probe head (trained on EchoNet-Dynamic)
  - Support set: k CAMUS 4CH examples with labels
  - Fine-tune ONLY the linear head on support set
  - Evaluate on remaining 50-k CAMUS examples
  - Repeat with 10 random seeds per k
  - k in {0, 1, 5, 10, 20}

k=0 is the zero-shot baseline (no CAMUS labels used).
"""
import math, os, sys, cv2, nibabel as nib, numpy as np, pandas as pd
import sklearn.metrics, torch, torch.nn.functional as F, tqdm, copy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import FrameTransformer

CAMUS_CSV    = "/data/ahmedaly/public/CAMUS_public/camus_split.csv"
WEIGHTS_PATH = "/home/ahmedaly/.cache/torch/hub/checkpoints/panecho.pt"
HEAD_PATH    = "output_dr_probe/best_head.pt"
OUTPUT       = "output_fewshot"

CLIP_LEN   = 16
NUM_CLIPS  = 4
IMAGE_SIZE = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)

K_SHOTS   = [0, 1, 5, 10, 20]
N_SEEDS   = 10


# ---- video loader -----------------------------------------------------------
def _proc_frame(f_bgr):
    f = cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB)
    f = cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
    top = (256 - IMAGE_SIZE) // 2
    t = t[:, top:top+IMAGE_SIZE, top:top+IMAGE_SIZE]
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def load_nifti_clips(path, n_clips=NUM_CLIPS):
    arr = nib.load(path).get_fdata()
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    T = arr.shape[2]
    frames = []
    for t in range(T):
        f = arr[:, :, t]
        f = cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)
        f_bgr = np.stack([f, f, f], axis=-1)
        frames.append(_proc_frame(f_bgr))
    clips = []
    for _ in range(n_clips):
        if T < CLIP_LEN:
            idxs = (list(range(T)) * math.ceil(CLIP_LEN / T))[:CLIP_LEN]
        else:
            start = np.random.randint(0, T - CLIP_LEN + 1)
            idxs = list(range(start, start + CLIP_LEN))
        clips.append(torch.stack([frames[i] for i in idxs], dim=1))
    return clips   # list of (3, T, 224, 224)


# ---- model ------------------------------------------------------------------
def build_backbone(device):
    backbone = FrameTransformer(
        arch="convnext_tiny", n_heads=8, n_layers=4,
        transformer_dropout=0., pooling="mean", clip_len=CLIP_LEN
    )
    weights = torch.load(WEIGHTS_PATH, map_location="cpu")["weights"]
    enc_weights = {k[len("encoder."):]: v for k, v in weights.items()
                   if k.startswith("encoder.")}
    backbone.load_state_dict(enc_weights, strict=False)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval().to(device)
    encoder_dim = backbone.encoder.n_features  # 768
    return backbone, encoder_dim


def load_head(encoder_dim, device):
    head = torch.nn.Linear(encoder_dim, 1)
    ckpt = torch.load(HEAD_PATH, map_location="cpu")
    head.load_state_dict(ckpt["head_state"])
    return head.to(device)


# ---- pre-extract features ---------------------------------------------------
@torch.no_grad()
def extract_all_features(backbone, items, device, n_clips=NUM_CLIPS):
    """Pre-extract averaged features for all CAMUS items → (N, D) tensor."""
    feats, efs = [], []
    for path, ef in tqdm.tqdm(items, desc="Extracting CAMUS features"):
        try:
            clips = load_nifti_clips(path, n_clips)
        except Exception as e:
            print(f"  skip {path}: {e}"); continue
        clip_feats = []
        for clip in clips:
            x = clip.unsqueeze(0).to(device)
            f = backbone(x)   # (1, D)
            clip_feats.append(f.squeeze(0))
        feats.append(torch.stack(clip_feats).mean(0))  # (D,)
        efs.append(float(ef))
    return torch.stack(feats), torch.tensor(efs, dtype=torch.float32)


# ---- bias-only calibration --------------------------------------------------
def calibrate_bias(head_init, support_feats, support_efs, device):
    """
    Analytically update only the scalar bias to correct the label-mean shift.

    With frozen weights w, the optimal bias for the support set is:
        b* = mean(ef - w · f)   over support examples.

    This is a 1-parameter closed-form update — no gradient, no overfitting.
    It directly corrects the source-to-target label mean shift.
    """
    head = copy.deepcopy(head_init).to(device)
    with torch.no_grad():
        sf = support_feats.to(device)
        se = support_efs.to(device)
        residuals = se - head(sf).squeeze(1)   # ef - w·f for each support example
        head.bias.data[0] += residuals.mean()
    head.eval()
    return head


# ---- evaluate ---------------------------------------------------------------
def evaluate(head, query_feats, query_efs, device):
    head.eval()
    with torch.no_grad():
        preds = head(query_feats.to(device)).squeeze(1).cpu().numpy()
    gt = query_efs.numpy()
    mae  = float(np.abs(gt - preds).mean())
    rmse = float(np.sqrt(((gt - preds)**2).mean()))
    r2   = float(sklearn.metrics.r2_score(gt, preds)) if len(gt) > 1 else float("nan")
    return mae, rmse, r2, preds


# ---- main -------------------------------------------------------------------
def main():
    np.random.seed(0); torch.manual_seed(0)
    device = torch.device("cuda")
    os.makedirs(OUTPUT, exist_ok=True)

    # Load CAMUS 4CH test items
    df = pd.read_csv(CAMUS_CSV)
    df = df[(df["split"] == "test") & (df["view"] == "4CH")].reset_index(drop=True)
    items = [(df["path"].iloc[i], float(df["EF"].iloc[i])) for i in range(len(df))]
    print(f"CAMUS 4CH test: {len(items)} items")

    # Build model
    print("Loading backbone...")
    backbone, enc_dim = build_backbone(device)
    head_init = load_head(enc_dim, device)
    print(f"  encoder_dim={enc_dim}, head loaded from {HEAD_PATH}")

    # Pre-extract all features once (saves time across seeds/k)
    print("Pre-extracting features for all CAMUS test items...")
    all_feats, all_efs = extract_all_features(backbone, items, device)
    print(f"  Features: {all_feats.shape}, EF range: {all_efs.min():.1f}–{all_efs.max():.1f}")

    # Zero-shot baseline (k=0)
    print("\n--- k=0 (zero-shot, no fine-tuning) ---")
    mae0, rmse0, r2_0, preds0 = evaluate(head_init, all_feats, all_efs, device)
    print(f"  MAE={mae0:.3f}  RMSE={rmse0:.3f}  R²={r2_0:.4f}")
    print(f"  pred μ={preds0.mean():.2f} σ={preds0.std():.2f} | gt μ={all_efs.mean():.2f} σ={all_efs.std():.2f}")

    # Few-shot experiments
    records = [{"k": 0, "seed": 0, "n_support": 0, "n_query": len(items),
                "mae": mae0, "rmse": rmse0, "r2": r2_0}]

    N = len(items)
    for k in [k for k in K_SHOTS if k > 0]:
        if k >= N:
            print(f"k={k} >= N={N}, skipping"); continue
        seed_maes, seed_r2s = [], []
        print(f"\n--- k={k} ({N_SEEDS} seeds) ---")
        for seed in range(N_SEEDS):
            rng = np.random.default_rng(seed)
            idxs = rng.permutation(N)
            sup_idx = idxs[:k]
            qry_idx = idxs[k:]

            sup_feats = all_feats[sup_idx]
            sup_efs   = all_efs[sup_idx]
            qry_feats = all_feats[qry_idx]
            qry_efs   = all_efs[qry_idx]

            head_ft = calibrate_bias(head_init, sup_feats, sup_efs, device)
            mae, rmse, r2, _ = evaluate(head_ft, qry_feats, qry_efs, device)
            seed_maes.append(mae); seed_r2s.append(r2)
            records.append({"k": k, "seed": seed, "n_support": k,
                            "n_query": len(qry_idx),
                            "mae": mae, "rmse": rmse, "r2": r2})

        print(f"  MAE = {np.mean(seed_maes):.3f} ± {np.std(seed_maes):.3f}")
        print(f"  R²  = {np.mean(seed_r2s):.4f} ± {np.std(seed_r2s):.4f}")

    # Save
    df_out = pd.DataFrame(records)
    df_out.to_csv(os.path.join(OUTPUT, "fewshot_camus_raw.csv"), index=False)

    # Summary (mean ± std per k)
    summary = df_out.groupby("k").agg(
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        r2_mean=("r2",  "mean"), r2_std=("r2",  "std"),
        n_query=("n_query", "first")
    ).reset_index()
    print("\n" + "="*55)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    summary.to_csv(os.path.join(OUTPUT, "fewshot_camus_summary.csv"), index=False)
    print(f"\nSaved to {OUTPUT}/")


if __name__ == "__main__":
    main()
