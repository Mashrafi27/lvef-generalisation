"""Post-hoc prediction-space TTA analysis across all models and OOD targets.

For every (model, target) pair where we already have prediction CSVs, apply:
  - baseline
  - mean shift:  y' = y + (mu_s_gt - mu_t_pred)
  - z-score match:  y' = (y - mu_t_pred) * (sigma_s_gt / sigma_t_pred) + mu_s_gt

"Source stats" (mu_s_gt, sigma_s_gt) come from EchoNet-Dynamic training label
distribution — these are legitimately known at training time, so using them is
zero-shot at test time.
"""
import os, sys, numpy as np, pandas as pd, sklearn.metrics

DYNAMIC_CSV = "/data/ahmedaly/public/EchoNet_Dynamic/EchoNet-Dynamic/FileList.csv"

# Source label stats (Dynamic TRAIN only — what the model saw during training)
df = pd.read_csv(DYNAMIC_CSV)
train_ef = df[df["Split"].str.upper() == "TRAIN"]["EF"].values
MU_S, SIGMA_S = float(train_ef.mean()), float(train_ef.std())
print(f"Source (Dynamic TRAIN) EF stats: mu={MU_S:.2f} sigma={SIGMA_S:.2f}\n")

# Registry of available pred CSVs: (model, target, path, gt_col, pred_col)
PRED_FILES = [
    ("EchoNet R(2+1)D", "Pediatric",
     "/home/ahmedaly/Mashrafi/EchoNet-Dynamic-Model/pediatric_ef_predictions.csv", "GT_EF", "Pred_EF"),
    ("EchoNet R(2+1)D", "CAMUS",
     "/home/ahmedaly/Mashrafi/EchoNet-Dynamic-Model/camus_ef_predictions.csv",     "GT_EF", "Pred_EF"),
    ("PanEcho",         "CAMUS",
     "/home/ahmedaly/Mashrafi/PanEcho/camus_ef_predictions.csv",                   "GT_EF", "Pred_EF"),
    ("EchoPrime",       "Dynamic",
     "/home/ahmedaly/Mashrafi/EchoPrime/echoprime_dynamic_ef.csv",                 "GT_EF", "Pred_EF"),
    ("EchoPrime",       "Pediatric",
     "/home/ahmedaly/Mashrafi/EchoPrime/echoprime_pediatric_ef.csv",               "GT_EF", "Pred_EF"),
    ("EchoPrime",       "CAMUS",
     "/home/ahmedaly/Mashrafi/EchoPrime/echoprime_camus_ef.csv",                   "GT_EF", "Pred_EF"),
    ("EchoCoTr",        "Dynamic",
     "/home/ahmedaly/Mashrafi/EchoCoTr/output_echocotr/dynamic_preds.csv",         "GT_EF", "Pred_EF"),
    ("EchoCoTr",        "Pediatric",
     "/home/ahmedaly/Mashrafi/EchoCoTr/output_echocotr/pediatric_preds.csv",       "GT_EF", "Pred_EF"),
    ("EchoCoTr",        "CAMUS",
     "/home/ahmedaly/Mashrafi/EchoCoTr/output_echocotr/camus_preds.csv",           "GT_EF", "Pred_EF"),
    ("CoReEcho",        "Dynamic",
     "/home/ahmedaly/Mashrafi/CoReEcho/output_coreecho/dynamic_preds.csv",         "GT_EF", "Pred_EF"),
    ("CoReEcho",        "Pediatric",
     "/home/ahmedaly/Mashrafi/CoReEcho/output_coreecho/pediatric_preds.csv",       "GT_EF", "Pred_EF"),
]


def metrics(y, yh):
    y, yh = np.asarray(y), np.asarray(yh)
    mae  = float(np.abs(y - yh).mean())
    rmse = float(np.sqrt(((y - yh) ** 2).mean()))
    r2   = float(sklearn.metrics.r2_score(y, yh)) if len(y) > 1 else float("nan")
    return mae, rmse, r2


rows = []
for model, target, path, gt_c, p_c in PRED_FILES:
    if not os.path.exists(path):
        print(f"[skip] missing: {path}")
        continue
    df = pd.read_csv(path)
    df = df.dropna(subset=[gt_c, p_c])
    y, yh = df[gt_c].values.astype(float), df[p_c].values.astype(float)
    mask = np.isfinite(y) & np.isfinite(yh)
    y, yh = y[mask], yh[mask]
    if len(y) == 0:
        print(f"[skip] {model}/{target}: no valid rows")
        continue
    mu_t, sigma_t = float(yh.mean()), float(yh.std())

    # baseline
    m0 = metrics(y, yh)

    # mean shift to source label mean
    yh_ms = yh + (MU_S - mu_t)
    m1 = metrics(y, yh_ms)

    # z-score match: rescale pred distribution to source label distribution
    if sigma_t > 1e-6:
        yh_zs = (yh - mu_t) * (SIGMA_S / sigma_t) + MU_S
    else:
        yh_zs = yh.copy()
    m2 = metrics(y, yh_zs)

    print(f"\n{model} — {target}  (n={len(y)})")
    print(f"  pred_dist: mu={mu_t:.2f} sigma={sigma_t:.2f}")
    print(f"  gt_dist:   mu={y.mean():.2f} sigma={y.std():.2f}")
    print(f"  baseline     MAE={m0[0]:6.3f}  RMSE={m0[1]:6.3f}  R2={m0[2]:+.3f}")
    print(f"  mean-shift   MAE={m1[0]:6.3f}  RMSE={m1[1]:6.3f}  R2={m1[2]:+.3f}  (delta={m1[0]-m0[0]:+.3f})")
    print(f"  z-score      MAE={m2[0]:6.3f}  RMSE={m2[1]:6.3f}  R2={m2[2]:+.3f}  (delta={m2[0]-m0[0]:+.3f})")

    for tag, (mae, rmse, r2) in [("none", m0), ("mean", m1), ("zscore", m2)]:
        rows.append(dict(model=model, target=target, mode=tag,
                         n=len(y), mae=mae, rmse=rmse, r2=r2,
                         pred_mu=mu_t, pred_sigma=sigma_t,
                         gt_mu=float(y.mean()), gt_sigma=float(y.std())))

out = pd.DataFrame(rows)
out.to_csv("/home/ahmedaly/Mashrafi/posthoc_tta_results.csv", index=False)
print("\n\nSaved posthoc_tta_results.csv")

# Print summary pivot
print("\n=== MAE by (model, target, mode) ===")
pivot = out.pivot_table(index=["model","target"], columns="mode", values="mae")
print(pivot.round(3).to_string())
