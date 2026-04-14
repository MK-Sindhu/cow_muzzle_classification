# Assisted by claude 
import json, numpy as np, pandas as pd, joblib
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from utils import load_params, ensure_dir

def evaluate_classical():
    return np.load("artifacts/features/y_test.npy"), joblib.load("models/model/model.pkl").predict(np.load("artifacts/features/X_test.npy"))

def load_model(ckpt_path, device):
    """Load a single model from checkpoint."""
    import torch, torch.nn as nn
    from torchvision import models
    ckpt = torch.load(ckpt_path, map_location=device)
    bb, nc, hd = ckpt["backbone"], ckpt["num_classes"], ckpt.get("head_dropout", 0.0)
    if bb == "resnet50":
        m = models.resnet50(weights=None); inf = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(hd), nn.Linear(inf, nc)) if hd > 0 else nn.Linear(inf, nc)
    elif bb == "resnet18":
        m = models.resnet18(weights=None); inf = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(hd), nn.Linear(inf, nc)) if hd > 0 else nn.Linear(inf, nc)
    elif bb == "vit_b_16":
        m = models.vit_b_16(weights=None); inf = m.heads.head.in_features
        m.heads.head = nn.Sequential(nn.Dropout(hd), nn.Linear(inf, nc)) if hd > 0 else nn.Linear(inf, nc)
    else:
        raise ValueError(f"Unsupported: {bb}")
    m.load_state_dict(ckpt["model_state_dict"]); m = m.to(device); m.eval()
    return m, nc

def evaluate_transfer(params):
    import torch, torch.nn.functional as F
    from torch.utils.data import Dataset
    from torchvision import transforms
    from PIL import Image
    cfg = params["train"]["transfer"]
    split_df = pd.read_csv("artifacts/train_dataset/split.csv")

    class RawDS(Dataset):
        def __init__(self, df): self.df = df.reset_index(drop=True)
        def __len__(self): return len(self.df)
        def __getitem__(self, i):
            r = self.df.iloc[i]; return Image.open(r["image_path"]).convert("RGB"), int(r["label"])

    isz = cfg["image_size"]; test_df = split_df[split_df["split"] == "test"].copy()
    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available(): device = "cpu"

    # Load models
    method = cfg.get("method", "single")
    model_list = []

    if method == "ensemble":
        meta = torch.load("models/model/ensemble_meta.pt", map_location="cpu")
        print(f"Ensemble: {meta['backbones']}")
        for mfile in meta["model_files"]:
            path = f"models/model/{mfile}"
            m, nc = load_model(path, device)
            model_list.append(m)
            print(f"  Loaded {mfile}")
    else:
        m, nc = load_model("models/model/model.pt", device)
        model_list.append(m)

    num_classes = nc

    # Build TTA transforms
    eval_tf = transforms.Compose([transforms.Resize((isz, isz)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    tta = cfg.get("tta_enable", False); tta_n = cfg.get("tta_copies", 15)
    tfs = [eval_tf]
    if tta:
        print(f"Using TTA with {tta_n} augmented + 1 clean per model")
        for _ in range(tta_n):
            tfs.append(transforms.Compose([
                transforms.Resize((isz + 24, isz + 24)),
                transforms.RandomResizedCrop(isz, scale=(0.85, 1.0), ratio=(0.92, 1.08)),
                transforms.RandomAffine(degrees=10, translate=(0.06, 0.06)),
                transforms.ColorJitter(brightness=0.12, contrast=0.12),
                transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]))

    # Predict: average softmax across ALL models × ALL TTA views
    raw = RawDS(test_df); yt, yp = [], []
    num_views = len(tfs) * len(model_list)
    print(f"Total prediction views per image: {len(tfs)} TTA x {len(model_list)} models = {num_views}")

    with torch.no_grad():
        for i in range(len(raw)):
            img, lab = raw[i]; yt.append(lab)
            avg_probs = torch.zeros(num_classes)
            for model in model_list:
                for tf in tfs:
                    t = tf(img).unsqueeze(0).to(device)
                    avg_probs += F.softmax(model(t), dim=1).cpu().squeeze(0)
            avg_probs /= num_views
            yp.append(avg_probs.argmax().item())

    return np.array(yt), np.array(yp)

def main():
    params = load_params(); family = params["train"]["family"]; ensure_dir("reports")
    if family in {"traditional", "mlp"}: yt, yp = evaluate_classical()
    elif family == "transfer": yt, yp = evaluate_transfer(params)
    else: raise ValueError(f"Unsupported: {family}")

    mf1 = f1_score(yt, yp, average="macro"); acc = accuracy_score(yt, yp)
    rep = classification_report(yt, yp, output_dict=True, zero_division=0); cm = confusion_matrix(yt, yp)
    try:
        with open("data/splits/label_map.json") as f: inv = {v: k for k, v in json.load(f).items()}
    except: inv = {}
    with open("reports/metrics.json", "w") as f:
        json.dump({"macro_f1": float(mf1), "accuracy": float(acc), "num_test_samples": int(len(yt))}, f, indent=2)
    rows = []
    for k, v in rep.items():
        if k.isdigit(): rows.append({"class_id": int(k), "class_name": inv.get(int(k), k),
            "precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"], "support": v["support"]})
    pd.DataFrame(rows).to_csv("reports/per_class_f1.csv", index=False)
    pd.DataFrame(cm).to_csv("reports/confusion_matrix.csv", index=False)
    pd.DataFrame({"y_true": yt, "y_pred": yp}).to_csv("reports/predictions.csv", index=False)
    print(f"\n{'='*50}\nTEST MACRO F1:  {mf1:.4f}\nTEST ACCURACY:  {acc:.4f}\nTEST SAMPLES:   {len(yt)}\n{'='*50}")
    if rows:
        print("\nPer-class F1 scores:")
        for r in sorted(rows, key=lambda x: x["f1"]):
            print(f"  {r['class_name']:25s} | F1={r['f1']:.3f} | support={r['support']}")

if __name__ == "__main__": main()