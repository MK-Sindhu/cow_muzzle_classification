# Assisted by Claude --- IGNORE ---
from pathlib import Path
import json, numpy as np, pandas as pd
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from utils import load_params, ensure_dir

def extract_hog(img_arr, cfg):
    return hog(img_arr, orientations=cfg["orientations"],
               pixels_per_cell=(cfg["pixels_per_cell"], cfg["pixels_per_cell"]),
               cells_per_block=(cfg["cells_per_block"], cfg["cells_per_block"]),
               feature_vector=True)

def extract_lbp_hist(img_arr, radius, n_points):
    lbp = local_binary_pattern(img_arr, n_points, radius, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points+3), range=(0, n_points+2), density=True)
    return hist

def main():
    params = load_params()
    family = params["transform"]["family"]
    split_df = pd.read_csv("data/splits/split.csv")
    out_dir = Path("artifacts/features"); train_ds_dir = Path("artifacts/train_dataset")
    ensure_dir(out_dir); ensure_dir(train_ds_dir)

    if family == "transfer":
        split_df.to_csv(train_ds_dir / "split.csv", index=False)
        meta = {"family": family, "num_rows": int(len(split_df)),
                "splits": split_df["split"].value_counts().to_dict()}
        with open(train_ds_dir / "meta.json", "w") as f: json.dump(meta, f, indent=2)
        with open(out_dir / "meta.json", "w") as f:
            json.dump({"family": family, "note": "Transfer uses image paths"}, f, indent=2)
        print(f"Saved transfer dataset metadata ({len(split_df)} images)")
        return

    hog_cfg = params["transform"]["hog"]; lbp_cfg = params["transform"]["lbp"]
    X, y, sc = [], [], []
    for _, row in split_df.iterrows():
        arr = np.array(Image.open(row["image_path"]).convert("L"))
        feat = extract_hog(arr, hog_cfg)
        if family == "mlp":
            feat = np.concatenate([feat, extract_lbp_hist(arr, lbp_cfg["radius"], lbp_cfg["n_points"])])
        X.append(feat); y.append(row["label"]); sc.append(row["split"])
    X = np.array(X, dtype=np.float32); y = np.array(y); sc = np.array(sc)
    for s in ["train","val","test"]:
        idx = sc==s; np.save(out_dir/f"X_{s}.npy", X[idx]); np.save(out_dir/f"y_{s}.npy", y[idx])
    split_df.to_csv(train_ds_dir / "split.csv", index=False)
    (train_ds_dir/"meta.json").write_text(json.dumps({"family":family,"feature_dim":int(X.shape[1])},indent=2))
    print(f"Saved features for family={family}, shape={X.shape}")

if __name__ == "__main__": main()