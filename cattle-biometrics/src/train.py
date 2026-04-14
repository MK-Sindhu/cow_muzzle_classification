# Assisted by Claude --- IGNORE ---
from pathlib import Path
import json, numpy as np, pandas as pd, joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from utils import load_params, ensure_dir
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from torchvision.models import (ResNet50_Weights, ResNet18_Weights,
    EfficientNet_B0_Weights, EfficientNet_B2_Weights, ViT_B_16_Weights)
from PIL import Image

class SplitDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True); self.transform = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        return self.transform(Image.open(r["image_path"]).convert("RGB")), int(r["label"])

def build_model(backbone, pretrained, num_classes, head_dropout=0.0):
    if backbone == "resnet50":
        m = models.resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        inf = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(inf, num_classes)) if head_dropout > 0 else nn.Linear(inf, num_classes)
    elif backbone == "resnet18":
        m = models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        inf = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(inf, num_classes)) if head_dropout > 0 else nn.Linear(inf, num_classes)
    elif backbone == "vit_b_16":
        m = models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        inf = m.heads.head.in_features
        m.heads.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(inf, num_classes)) if head_dropout > 0 else nn.Linear(inf, num_classes)
    else: raise ValueError(f"Unsupported: {backbone}")
    return m

def freeze_all(m):
    for p in m.parameters(): p.requires_grad = False
def unfreeze_head(m, bb):
    if bb.startswith("resnet"):
        for p in m.fc.parameters(): p.requires_grad = True
    elif bb == "vit_b_16":
        for p in m.heads.parameters(): p.requires_grad = True
def unfreeze_partial(m, bb):
    if bb in ("resnet50","resnet18"):
        for p in m.layer4.parameters(): p.requires_grad = True
        for p in m.fc.parameters(): p.requires_grad = True
    elif bb == "vit_b_16":
        for block in m.encoder.layers[-3:]:
            for p in block.parameters(): p.requires_grad = True
        for p in m.heads.parameters(): p.requires_grad = True
def unfreeze_full(m):
    for p in m.parameters(): p.requires_grad = True

def train_one_model(backbone, model_cfg, shared_cfg, train_loader, val_loader,
                    num_classes, device, seed, save_path):
    """Train a single model and save checkpoint. Returns best val F1."""
    torch.manual_seed(seed); np.random.seed(seed)
    hd = model_cfg.get("head_dropout", 0.0)
    model = build_model(backbone, shared_cfg["pretrained"], num_classes, hd).to(device)
    print(f"\n{'='*50}")
    print(f"Training: {backbone} ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")
    print(f"{'='*50}")

    freeze_all(model); unfreeze_head(model, backbone)
    print(f"Phase 1 trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
        lr=model_cfg["lr_head"], weight_decay=model_cfg["weight_decay"])

    epochs = model_cfg["epochs"]
    freeze_ep = model_cfg["freeze_backbone_epochs"]
    unf_mode = model_cfg.get("unfreeze_mode", "partial")
    sched_type = shared_cfg.get("scheduler", "plateau")
    scheduler = None
    history = []; best_state = None; best_vf1 = -1.0; pat = 15; pat_cnt = 0

    for ep in range(1, epochs+1):
        if ep == freeze_ep+1:
            if unf_mode == "partial":
                print(f"  >> Partial unfreeze at epoch {ep}"); unfreeze_partial(model, backbone)
            else:
                print(f"  >> Full unfreeze at epoch {ep}"); unfreeze_full(model)
            trainable = [p for p in model.parameters() if p.requires_grad]
            print(f"  >> Phase 2 trainable: {sum(p.numel() for p in trainable)/1e6:.2f}M")
            optimizer = torch.optim.AdamW(trainable, lr=model_cfg["lr_finetune"],
                weight_decay=model_cfg["weight_decay"])
            if sched_type == "plateau":
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                    factor=shared_cfg.get("plateau_factor",0.5),
                    patience=shared_cfg.get("plateau_patience",8), min_lr=1e-6)

        model.train(); lsum, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(); loss = criterion(model(xb), yb)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            lsum += loss.item()*xb.size(0); n += xb.size(0)
        tloss = lsum/max(n,1)

        model.eval(); yt, yp = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                yp.extend(model(xb.to(device)).argmax(1).cpu().numpy().tolist())
                yt.extend(yb.numpy().tolist())
        vf1 = f1_score(yt, yp, average="macro"); lr = optimizer.param_groups[0]['lr']
        if ep > freeze_ep and scheduler: scheduler.step(vf1)

        history.append({"epoch":ep, "train_loss":float(tloss), "val_macro_f1":float(vf1)})
        print(f"  Epoch {ep}/{epochs} | loss={tloss:.4f} | val_f1={vf1:.4f} | lr={lr:.6f}")
        if vf1 > best_vf1:
            best_vf1 = vf1; best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}; pat_cnt = 0
        else: pat_cnt += 1
        if ep > freeze_ep+15 and pat_cnt >= pat:
            print(f"  >> Early stopping at epoch {ep}"); break
        if ep > freeze_ep and lr < 2e-6:
            print(f"  >> LR too low, stopping"); break

    torch.save({"model_state_dict":best_state, "backbone":backbone, "num_classes":num_classes,
        "image_size":shared_cfg["image_size"], "head_dropout":hd}, save_path)
    print(f"  >> Saved {backbone} to {save_path} (best val F1: {best_vf1:.4f})")
    return best_vf1, history

def build_traditional_model(cfg, seed):
    return Pipeline([("scaler", StandardScaler()),
        ("svm", SVC(C=cfg["C"], kernel=cfg["kernel"], gamma=cfg["gamma"], random_state=seed, class_weight="balanced"))])
def build_mlp_model(cfg, seed):
    return Pipeline([("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden_dims"]), max_iter=cfg["epochs"],
            learning_rate_init=cfg["lr"], random_state=seed, early_stopping=True, validation_fraction=0.15))])

def train_transfer(params):
    seed = params["seed"]; cfg = params["train"]["transfer"]; isz = cfg["image_size"]
    split_df = pd.read_csv("artifacts/train_dataset/split.csv")
    train_df = split_df[split_df["split"]=="train"].copy()
    val_df = split_df[split_df["split"]=="val"].copy()
    nc = int(split_df["label"].nunique())
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Classes: {nc}")

    # Build transforms
    train_tf = transforms.Compose([
        transforms.Resize((isz+32, isz+32)),
        transforms.RandomResizedCrop(isz, scale=(cfg.get("aug_scale_min",0.70), 1.0), ratio=(0.85, 1.15)),
        transforms.RandomAffine(degrees=cfg.get("aug_rotation",20),
            translate=(cfg.get("aug_translate",0.15), cfg.get("aug_translate",0.15))),
        transforms.ColorJitter(brightness=cfg.get("aug_brightness",0.30), contrast=cfg.get("aug_contrast",0.30),
            saturation=cfg.get("aug_saturation",0.15), hue=cfg.get("aug_hue",0.04)),
        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        transforms.RandomErasing(p=cfg.get("aug_erasing",0.2), scale=(0.02,0.15)),
    ])
    eval_tf = transforms.Compose([transforms.Resize((isz,isz)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    train_ds = SplitDataset(train_df, train_tf); val_ds = SplitDataset(val_df, eval_tf)
    device = cfg["device"]
    if device=="cuda" and not torch.cuda.is_available(): device="cpu"

    # Build loaders
    if cfg.get("use_weighted_sampler", False):
        cc = train_df["label"].value_counts().sort_index()
        sw = train_df["label"].map(lambda y: 1.0/cc[y]).astype(float).to_numpy()
        sampler = WeightedRandomSampler(torch.DoubleTensor(sw), len(sw), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler,
            num_workers=cfg["num_workers"], pin_memory=(device=="cuda"))
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
            num_workers=cfg["num_workers"], pin_memory=(device=="cuda"))
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=(device=="cuda"))

    method = cfg.get("method", "single")
    all_history = []

    if method == "ensemble":
        # Train each backbone sequentially
        ensemble_cfgs = cfg["ensemble_backbones"]
        best_vf1s = []
        for i, mcfg in enumerate(ensemble_cfgs):
            bb = mcfg["backbone"]
            save_path = f"models/model/model_{i}_{bb}.pt"
            vf1, hist = train_one_model(
                backbone=bb, model_cfg=mcfg, shared_cfg=cfg,
                train_loader=train_loader, val_loader=val_loader,
                num_classes=nc, device=device, seed=seed+i, save_path=save_path)
            best_vf1s.append(vf1)
            for h in hist:
                h["model"] = bb
            all_history.extend(hist)

        # Save ensemble metadata
        ensemble_meta = {
            "method": "ensemble",
            "num_models": len(ensemble_cfgs),
            "backbones": [m["backbone"] for m in ensemble_cfgs],
            "model_files": [f"model_{i}_{m['backbone']}.pt" for i, m in enumerate(ensemble_cfgs)],
            "val_f1_per_model": [float(v) for v in best_vf1s],
        }
        torch.save(ensemble_meta, "models/model/ensemble_meta.pt")

        # Also save a dummy model.pt so DVC output tracking works
        torch.save(ensemble_meta, "models/model/model.pt")

        best_vf1 = max(best_vf1s)
        print(f"\n{'='*50}")
        print(f"ENSEMBLE TRAINING COMPLETE")
        for i, mcfg in enumerate(ensemble_cfgs):
            print(f"  {mcfg['backbone']}: val_f1={best_vf1s[i]:.4f}")
        print(f"{'='*50}")

    else:
        # Single model training (backwards compatible)
        bb = cfg.get("backbone", "resnet50")
        mcfg = {"backbone": bb, "freeze_backbone_epochs": cfg["freeze_backbone_epochs"],
                "unfreeze_mode": cfg.get("unfreeze_mode","partial"),
                "lr_head": cfg["lr_head"], "lr_finetune": cfg["lr_finetune"],
                "weight_decay": cfg["weight_decay"], "head_dropout": cfg.get("head_dropout",0.0),
                "epochs": cfg["epochs"]}
        best_vf1, all_history = train_one_model(
            backbone=bb, model_cfg=mcfg, shared_cfg=cfg,
            train_loader=train_loader, val_loader=val_loader,
            num_classes=nc, device=device, seed=seed, save_path="models/model/model.pt")

    with open("reports/train_metrics.json","w") as f:
        json.dump({"val_macro_f1":float(best_vf1)},f,indent=2)
    pd.DataFrame(all_history).to_csv("reports/history.csv",index=False)
    print(f"\nBest validation macro F1: {best_vf1:.4f}")
    return best_vf1

def main():
    params = load_params(); family = params["train"]["family"]; seed = params["seed"]
    ensure_dir("models/model"); ensure_dir("reports")
    if family == "traditional":
        Xt,yt = np.load("artifacts/features/X_train.npy"),np.load("artifacts/features/y_train.npy")
        Xv,yv = np.load("artifacts/features/X_val.npy"),np.load("artifacts/features/y_val.npy")
        m = build_traditional_model(params["train"]["traditional"],seed); m.fit(Xt,yt)
        vf = f1_score(yv, m.predict(Xv), average="macro"); joblib.dump(m,"models/model/model.pkl")
        with open("reports/train_metrics.json","w") as f: json.dump({"val_macro_f1":float(vf)},f,indent=2)
        pd.DataFrame([{"epoch":1,"train_loss":0.0,"val_macro_f1":float(vf)}]).to_csv("reports/history.csv",index=False)
        print(f"Validation macro F1: {vf:.4f}")
    elif family == "mlp":
        Xt,yt = np.load("artifacts/features/X_train.npy"),np.load("artifacts/features/y_train.npy")
        Xv,yv = np.load("artifacts/features/X_val.npy"),np.load("artifacts/features/y_val.npy")
        m = build_mlp_model(params["train"]["mlp"],seed); m.fit(Xt,yt)
        vf = f1_score(yv, m.predict(Xv), average="macro"); joblib.dump(m,"models/model/model.pkl")
        with open("reports/train_metrics.json","w") as f: json.dump({"val_macro_f1":float(vf)},f,indent=2)
        pd.DataFrame([{"epoch":1,"train_loss":0.0,"val_macro_f1":float(vf)}]).to_csv("reports/history.csv",index=False)
        print(f"Validation macro F1: {vf:.4f}")
    elif family == "transfer": train_transfer(params)
    else: raise ValueError(f"Unsupported: {family}")

if __name__ == "__main__": main()