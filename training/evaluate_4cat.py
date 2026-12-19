"""
Evaluate the deployed 4-class TF.js model on the FER2013 test split.

The model is run with a small NumPy re-implementation of its layers
(Conv2D, BatchNormalization, MaxPooling2D, Flatten, Dense), so no
TensorFlow install is needed. Preprocessing matches web/index.html:
grayscale -> 48x48 -> divide by 255.

Usage:
    python training/evaluate_4cat.py --data path/to/fer2013/test

Outputs (docs/results/):
    metrics.json, classification_report.txt,
    confusion_matrix.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model" / "tfjs_4cat"
OUT_DIR = ROOT / "docs" / "results"
IMG_SIZE = 48


# ---------------------------------------------------------------- model I/O
def load_tfjs_layers_model(model_dir: Path):
    """Read model.json + shard .bin files; return (layer configs, weights by name)."""
    meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    layers = meta["modelTopology"]["model_config"]["config"]["layers"]

    weights = {}
    for group in meta["weightsManifest"]:
        buf = b"".join((model_dir / p).read_bytes() for p in group["paths"])
        offset = 0
        for spec in group["weights"]:
            if spec.get("dtype", "float32") != "float32" or "quantization" in spec:
                raise ValueError(f"Unsupported weight format: {spec['name']}")
            size = int(np.prod(spec["shape"])) if spec["shape"] else 1
            arr = np.frombuffer(buf, dtype="<f4", count=size, offset=offset)
            weights[spec["name"]] = arr.reshape(spec["shape"])
            offset += size * 4
    return layers, weights


# ---------------------------------------------------------------- layers
def conv2d_same(x, kernel, bias):
    """x: (N,H,W,C), kernel: (kh,kw,C,F), stride 1, 'same' padding."""
    kh, kw = kernel.shape[:2]
    ph, pw = kh // 2, kw // 2
    xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
    patches = sliding_window_view(xp, (kh, kw), axis=(1, 2))  # N,H,W,C,kh,kw
    return np.einsum("nhwcij,ijcf->nhwf", patches, kernel, optimize=True) + bias


def maxpool2x2(x):
    n, h, w, c = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, : h2 * 2, : w2 * 2].reshape(n, h2, 2, w2, 2, c).max(axis=(2, 4))


def batchnorm(x, w, name, eps):
    g, b = w[f"{name}/gamma"], w[f"{name}/beta"]
    m, v = w[f"{name}/moving_mean"], w[f"{name}/moving_variance"]
    return (x - m) / np.sqrt(v + eps) * g + b


def activate(x, kind):
    if kind == "relu":
        return np.maximum(x, 0)
    if kind == "softmax":
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    if kind in (None, "linear"):
        return x
    raise ValueError(f"Unsupported activation: {kind}")


def forward(x, layers, w):
    for layer in layers:
        kind, cfg = layer["class_name"], layer["config"]
        name = cfg.get("name")
        if kind in ("InputLayer", "Dropout"):  # dropout is off at inference
            continue
        if kind == "Conv2D":
            if cfg["strides"] != [1, 1] or cfg["padding"] != "same":
                raise ValueError(f"Unsupported Conv2D config in {name}")
            x = activate(conv2d_same(x, w[f"{name}/kernel"], w[f"{name}/bias"]), cfg["activation"])
        elif kind == "BatchNormalization":
            x = batchnorm(x, w, name, cfg["epsilon"])
        elif kind == "MaxPooling2D":
            if cfg["pool_size"] != [2, 2] or cfg["strides"] != [2, 2]:
                raise ValueError(f"Unsupported pooling config in {name}")
            x = maxpool2x2(x)
        elif kind == "Flatten":
            x = x.reshape(x.shape[0], -1)
        elif kind == "Dense":
            x = activate(x @ w[f"{name}/kernel"] + w[f"{name}/bias"], cfg["activation"])
        else:
            raise ValueError(f"Unsupported layer: {kind}")
    return x


# ---------------------------------------------------------------- data
def load_image(path: Path):
    img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[..., None] / 255.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="FER2013 test folder (contains angry/, happy/, ...)")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    class_names = json.loads((MODEL_DIR / "class_names_4cat.json").read_text(encoding="utf-8"))
    layers, weights = load_tfjs_layers_model(MODEL_DIR)

    files, labels = [], []
    for idx, cls in enumerate(class_names):
        cls_files = sorted(p for p in (args.data / cls).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not cls_files:
            raise SystemExit(f"No images found in {args.data / cls}")
        files += cls_files
        labels += [idx] * len(cls_files)
    y_true = np.array(labels)
    print(f"Classes: {class_names} | test images: {len(files)}")

    preds = []
    for i in range(0, len(files), args.batch):
        batch = np.stack([load_image(p) for p in files[i : i + args.batch]])
        preds.append(forward(batch, layers, weights).argmax(axis=1))
        print(f"\r  {min(i + args.batch, len(files))}/{len(files)}", end="", flush=True)
    print()
    y_pred = np.concatenate(preds)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
    cm = confusion_matrix(y_true, y_pred)
    print(report)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    (OUT_DIR / "metrics.json").write_text(json.dumps({
        "model": "model/tfjs_4cat",
        "dataset": "FER2013 test split, classes: " + ", ".join(class_names),
        "n_test_images": int(len(files)),
        "per_class_count": {c: int((y_true == i).sum()) for i, c in enumerate(class_names)},
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "confusion_matrix": cm.tolist(),
    }, indent=2), encoding="utf-8")

    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for r in range(len(class_names)):
        for c in range(len(class_names)):
            ax.text(c, r, f"{cm_norm[r, c]:.2f}\n({cm[r, c]})", ha="center", va="center",
                    fontsize=9, color="white" if cm_norm[r, c] > 0.5 else "black")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"FER2013 test (4 classes) - accuracy {acc:.3f}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (row-normalized)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
