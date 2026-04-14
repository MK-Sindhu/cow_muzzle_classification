# Assisted by Claude --- IGNORE ---
from pathlib import Path
import shutil
import random
import csv
import json
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageChops
from skimage import exposure
from utils import load_params, ensure_dir, save_json

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def find_dataset_root(raw_root: Path) -> Path:
    children = [p for p in raw_root.iterdir() if p.is_dir()]
    if not children:
        raise FileNotFoundError(f"No class folders found inside {raw_root}")
    direct_class_like = [p for p in children if any(is_image(x) for x in p.iterdir())]
    if direct_class_like:
        return raw_root
    if len(children) == 1:
        return children[0]
    return raw_root


def apply_clahe(img: Image.Image, color_mode: str) -> Image.Image:
    arr = np.array(img)
    if color_mode == "grayscale":
        arr = exposure.equalize_adapthist(arr)
        arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="L")
    else:
        out = np.zeros_like(arr)
        for c in range(arr.shape[2]):
            ch = exposure.equalize_adapthist(arr[:, :, c])
            out[:, :, c] = (ch * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")


def center_crop(img: Image.Image, ratio: float) -> Image.Image:
    w, h = img.size
    new_w, new_h = int(w * ratio), int(h * ratio)
    left, top = (w - new_w) // 2, (h - new_h) // 2
    return img.crop((left, top, left + new_w, top + new_h))


def preprocess_image(img, color_mode, processed_version, image_size, center_crop_ratio=1.0):
    if color_mode == "grayscale":
        img = img.convert("L")
    else:
        img = img.convert("RGB")
    if center_crop_ratio < 1.0:
        img = center_crop(img, center_crop_ratio)
    img = img.resize((image_size, image_size), Image.LANCZOS)
    if processed_version in ("v2", "v3"):
        img = apply_clahe(img, color_mode)
    return img


def augment_image(img: Image.Image, aug_cfg: dict, rng: random.Random) -> Image.Image:
    result = img.copy()
    # Rotation
    angle = rng.uniform(-aug_cfg.get("rotation", 10), aug_cfg.get("rotation", 10))
    result = result.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    # Brightness
    br = aug_cfg.get("brightness", 0.15)
    result = ImageEnhance.Brightness(result).enhance(1.0 + rng.uniform(-br, br))
    # Contrast
    cr = aug_cfg.get("contrast", 0.15)
    result = ImageEnhance.Contrast(result).enhance(1.0 + rng.uniform(-cr, cr))
    # Scale crop
    sm = aug_cfg.get("scale_min", 0.85)
    scale = rng.uniform(sm, 1.0)
    w, h = result.size
    nw, nh = int(w * scale), int(h * scale)
    left, top = rng.randint(0, w - nw), rng.randint(0, h - nh)
    result = result.crop((left, top, left + nw, top + nh)).resize((w, h), Image.LANCZOS)
    # Translate
    tr = aug_cfg.get("translate", 0.06)
    tx, ty = int(rng.uniform(-tr, tr) * w), int(rng.uniform(-tr, tr) * h)
    result = ImageChops.offset(result, tx, ty)
    # Noise
    ns = aug_cfg.get("gaussian_noise_std", 0.01)
    if ns > 0:
        arr = np.array(result, dtype=np.float32) / 255.0
        arr = np.clip(arr + np.random.normal(0, ns, arr.shape).astype(np.float32), 0, 1)
        result = Image.fromarray((arr * 255).astype(np.uint8))
    return result


def compute_split_counts(n):
    n_test = max(1, round(0.10 * n))
    n_trainval = n - n_test
    if n_trainval < 2:
        raise ValueError(f"Need at least 2 train/val images, got {n_trainval}")
    n_val = max(1, round(0.10 * n_trainval))
    if n_val >= n_trainval:
        n_val = n_trainval - 1
    n_train = n_trainval - n_val
    if n_train < 1:
        n_train, n_val = 1, n_trainval - 1
    return n_train, n_val, n_test


def main():
    params = load_params()
    seed = params["seed"]
    cfg = params["prepare"]
    random.seed(seed)
    np.random.seed(seed)

    raw_root = Path("data/raw")
    dataset_root = find_dataset_root(raw_root)
    processed_root = Path("data/processed")
    splits_dir = Path("data/splits")

    if processed_root.exists():
        shutil.rmtree(processed_root)
    if splits_dir.exists():
        shutil.rmtree(splits_dir)
    ensure_dir(processed_root)
    ensure_dir(splits_dir)

    image_size = cfg["image_size"]
    min_images = cfg["min_images_per_class"]
    color_mode = cfg["color_mode"]
    processed_version = cfg["processed_version"]
    center_crop_ratio = cfg.get("center_crop_ratio", 1.0)

    # Exclusion list
    exclude_classes = set(cfg.get("exclude_classes", []))
    if exclude_classes:
        print(f"Excluding classes: {exclude_classes}")

    offline_aug_cfg = cfg.get("offline_aug", {})
    offline_aug_enable = offline_aug_cfg.get("enable", False) and processed_version == "v3"
    min_train_per_class = offline_aug_cfg.get("min_train_per_class", 80)

    classes = []
    class_counts = {}
    for class_dir in sorted(dataset_root.iterdir()):
        if not class_dir.is_dir():
            continue
        # Skip excluded classes
        if class_dir.name in exclude_classes:
            print(f"  Skipping excluded class: {class_dir.name}")
            continue
        imgs = sorted([p for p in class_dir.iterdir() if is_image(p)])
        if len(imgs) < min_images:
            continue
        classes.append((class_dir.name, imgs))
        class_counts[class_dir.name] = len(imgs)

    if not classes:
        raise RuntimeError(f"No valid classes found after filtering.")

    label_map = {name: idx for idx, (name, _) in enumerate(classes)}
    save_json(label_map, splits_dir / "label_map.json")
    save_json(class_counts, splits_dir / "class_counts.json")

    rows = []
    split_summary = {
        "num_classes": len(classes), "num_images_total": 0, "num_augmented": 0,
        "train": 0, "val": 0, "test": 0, "processed_version": processed_version,
        "image_size": image_size, "color_mode": color_mode, "seed": seed,
    }

    aug_rng = random.Random(seed + 1000)

    for class_name, imgs in classes:
        imgs = imgs[:]
        random.shuffle(imgs)
        n_train, n_val, n_test = compute_split_counts(len(imgs))
        split_names = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test

        class_out = processed_root / class_name
        ensure_dir(class_out)
        train_processed = []

        for src_path, split in zip(imgs, split_names):
            dst_path = class_out / src_path.name
            img = Image.open(src_path)
            img = preprocess_image(img, color_mode, processed_version, image_size, center_crop_ratio)
            img.save(dst_path)
            rows.append({"image_path": str(dst_path).replace("\\", "/"),
                          "label": label_map[class_name], "label_name": class_name,
                          "split": split, "is_augmented": False})
            split_summary[split] += 1
            split_summary["num_images_total"] += 1
            if split == "train":
                train_processed.append((dst_path, img))

        if offline_aug_enable and len(train_processed) < min_train_per_class:
            n_needed = min_train_per_class - len(train_processed)
            print(f"  Augmenting '{class_name}': {len(train_processed)} -> "
                  f"{min_train_per_class} ({n_needed} synthetic)")
            for i in range(n_needed):
                src_path, src_img = aug_rng.choice(train_processed)
                aug_img = augment_image(src_img, offline_aug_cfg, aug_rng)
                aug_name = f"aug_{i:04d}_{src_path.name}"
                aug_path = class_out / aug_name
                aug_img.save(aug_path)
                rows.append({"image_path": str(aug_path).replace("\\", "/"),
                              "label": label_map[class_name], "label_name": class_name,
                              "split": "train", "is_augmented": True})
                split_summary["train"] += 1
                split_summary["num_images_total"] += 1
                split_summary["num_augmented"] += 1

    with open(splits_dir / "split.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "label_name", "split", "is_augmented"])
        writer.writeheader()
        writer.writerows(rows)

    save_json(split_summary, splits_dir / "split_summary.json")
    print(json.dumps(split_summary, indent=2))

    import pandas as pd
    df = pd.DataFrame(rows)
    train_counts = df[df["split"] == "train"].groupby("label_name").size().sort_values()
    print("\nPer-class training counts (after augmentation):")
    print(train_counts.to_string())
    test_counts = df[df["split"] == "test"].groupby("label_name").size().sort_values()
    print("\nPer-class TEST counts:")
    print(test_counts.to_string())


if __name__ == "__main__":
    main()