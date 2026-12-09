r"""
End-to-end pest monitoring evaluation: DETECT -> CROP -> CLASSIFY
==================================================================
Answers the reviewer question: "Can detection and classification work together
as ONE monitoring system?"

What it does
------------
For every INSECT204 test image:
  A. Classifier on the FULL image            (what the paper reports now)
  B. YOLO11n detects the pest -> best box is cropped -> classifier on the CROP
     (the cascade; falls back to the full image when nothing is detected)
It reports detection rate, Top-1/Top-5, macro/weighted F1 for A and B, accuracy
of A vs B on the SAME detected subset, and latency per stage.

It also runs a SANITY AUDIT first. Weighted recall is mathematically identical
to accuracy, so Top-1 = 5% together with weighted F1 = 51% is a red flag. The
audit prints these numbers side by side and warns if the classifier looks like
it is near chance.

Optional demo mode draws boxes + predicted species on AgroPest-12 test images,
which gives a figure for the paper showing the full pipeline.

Usage (PowerShell, from E:\Research\8.August\LightPestFormer_12.08.2026, one line)
----------------------------------------------------------------------------------
  python e2e_pipeline_eval.py --classifier "Result\best_lightpestformer.pth"
      --detector "Result\yolo11n_agropest12\weights\best.pt"
      --test-csv "E:\Research\12.08.2026\Dataset\INSECT204\insect204_test.csv"
      --out e2e_results

  Quick smoke test first:  add  --limit 200

  Demo figure (AgroPest-12 test images):
      --demo-images "E:\Research\12.08.2026\Dataset\AgroPest-12\test\images"
      --demo-out e2e_demo

Notes
-----
  * Class order, embed_dim, dropout and image size are read from the checkpoint, which
    train_insect204.py saved. Preprocessing matches get_val_transform() in that file.
  * The CSV needs the columns 'label' and 'filepath' (what preprocess_fast.py produced).

Requires: torch, torchvision, ultralytics, pillow (pip install ultralytics)
"""

import argparse
import csv
import importlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision import transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------

def read_csv_samples(csv_path, path_col, label_col, data_root):
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"CSV is empty: {csv_path}")
    cols = list(rows[0].keys())
    pcol = path_col or next((c for c in cols if c.lower() in (
        "path", "filepath", "file_path", "image", "image_path", "img_path", "filename", "file")), None)
    lcol = label_col or next((c for c in cols if c.lower() in (
        "label", "class", "class_name", "class_id", "species", "category", "target", "name")), None)
    if pcol is None or lcol is None:
        sys.exit(f"Could not detect columns in {csv_path}. Columns found: {cols}. "
                 f"Pass --path-col and --label-col.")
    samples = []
    for r in rows:
        p = Path(r[pcol])
        if not p.is_absolute() and data_root:
            p = Path(data_root) / p
        samples.append((p, str(r[lcol]).strip()))
    return samples


def build_class_list(labels):
    uniq = set(labels)
    if all(u.lstrip("-").isdigit() for u in uniq):
        return sorted(uniq, key=int)
    return sorted(uniq)


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------

def load_classifier(args, device):
    """Rebuild the model exactly as train_insect204.py did, using what the checkpoint saved.

    The checkpoint written by train_insect204.py holds: state_dict, class_to_idx, args, epoch,
    val_top1. class_to_idx is in order of first appearance in the train CSV (NOT sorted), so it
    must be read from the checkpoint, never rebuilt.
    """
    sys.path.insert(0, str(Path(args.repo).resolve()))
    try:
        mod = importlib.import_module(args.model_module)
    except ModuleNotFoundError as e:
        sys.exit(f"Cannot import '{args.model_module}' from {args.repo}: {e}\n"
                 f"Run this script from the folder that contains lightpestformer.py, "
                 f"or use --repo / --model-module.")
    cls = getattr(mod, args.model_class)

    ckpt = torch.load(args.classifier, map_location="cpu", weights_only=False)
    if not (isinstance(ckpt, dict) and "state_dict" in ckpt and "class_to_idx" in ckpt):
        sys.exit("Checkpoint has no 'state_dict' / 'class_to_idx'. Expected the file saved by "
                 "train_insect204.py (best_lightpestformer.pth).")

    class_to_idx = ckpt["class_to_idx"]
    train_args = ckpt.get("args", {}) or {}
    num_classes = len(class_to_idx)
    embed_dim = train_args.get("embed_dim", 512)
    dropout = train_args.get("dropout", 0.4)
    img_size = train_args.get("img_size", 224)
    print(f"Checkpoint: epoch {ckpt.get('epoch')}, saved val Top-1 = {ckpt.get('val_top1')}")
    print(f"Rebuilding model: classes={num_classes}, embed_dim={embed_dim}, "
          f"dropout={dropout}, img_size={img_size}")

    model = cls(num_classes=num_classes, embed_dim=embed_dim, dropout=dropout, pretrained=False)
    state = {k.replace("module.", "", 1): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state)  # strict on purpose: fail loudly if anything differs

    classes = [None] * num_classes
    for name, i in class_to_idx.items():
        classes[i] = name
    return model.to(device).eval(), classes, img_size


def classify(model, tf, img, device, k=5):
    x = tf(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        probs = out.softmax(dim=1)[0]
    top = probs.topk(min(k, probs.numel()))
    return top.indices.tolist(), top.values.tolist()


def detect_best_box(det, img, conf, iou, imgsz, pad):
    res = det.predict(img, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return None
    b = res.boxes
    i = int(b.conf.argmax())
    x1, y1, x2, y2 = b.xyxy[i].tolist()
    w, h = img.size
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(0, x1 - pad * bw), max(0, y1 - pad * bh)
    x2, y2 = min(w, x2 + pad * bw), min(h, y2 + pad * bh)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return (int(x1), int(y1), int(x2), int(y2)), float(b.conf[i])


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

def metrics(y_true, y_pred, top5_hits=None):
    n = len(y_true)
    if n == 0:
        return {}
    labels = sorted(set(y_true) | set(y_pred))
    tp, fp, fn, sup = Counter(), Counter(), Counter(), Counter(y_true)
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    f1, rec = {}, {}
    for c in labels:
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        r = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1[c] = 2 * prec * r / (prec + r) if (prec + r) else 0.0
        rec[c] = r
    out = {
        "n": n,
        "top1": sum(tp.values()) / n,
        "macro_f1": sum(f1.values()) / len(labels),
        "weighted_f1": sum(f1[c] * sup[c] for c in labels) / n,
        "weighted_recall": sum(rec[c] * sup[c] for c in labels) / n,
        "distinct_predicted_classes": len(set(y_pred)),
    }
    if top5_hits is not None:
        out["top5"] = sum(top5_hits) / n
    return out


def pct(x):
    return f"{100 * x:.2f}%"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ----------------------------------------------------------------------
# Demo figure
# ----------------------------------------------------------------------

def run_demo(args, det, model, tf, device, classes):
    out_dir = Path(args.demo_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in Path(args.demo_images).rglob("*") if p.suffix.lower() in IMG_EXTS)
    step = max(1, len(imgs) // args.demo_n)
    for p in imgs[::step][:args.demo_n]:
        img = Image.open(p).convert("RGB")
        res = det.predict(img, conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False)[0]
        draw = ImageDraw.Draw(img)
        if res.boxes is not None:
            order = res.boxes.conf.argsort(descending=True)[:5]
            for i in order.tolist():
                x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
                crop = img.crop((int(x1), int(y1), int(x2), int(y2)))
                if crop.size[0] < 4 or crop.size[1] < 4:
                    continue
                idx, pr = classify(model, tf, crop, device, k=1)
                label = f"{classes[idx[0]]} {pr[0]:.2f}"
                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
                draw.text((x1 + 3, max(0, y1 - 12)), label, fill=(255, 255, 0))
        img.save(out_dir / f"{p.stem}_pipeline.jpg")
    print(f"Demo images saved to {out_dir.resolve()}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="End-to-end detect -> crop -> classify evaluation")
    ap.add_argument("--repo", default=".", help="LightPestFormer repo root (contains models/)")
    ap.add_argument("--model-module", default="lightpestformer")
    ap.add_argument("--model-class", default="LightPestFormer")
    ap.add_argument("--classifier", required=True, help="LightPestFormer .pth checkpoint")
    ap.add_argument("--detector", required=True, help="YOLO11n .pt trained on AgroPest-12")
    ap.add_argument("--test-csv", help="INSECT204 test CSV")
    ap.add_argument("--train-csv", help="Not needed: class order is read from the checkpoint")
    ap.add_argument("--data-root", help="Prefix for relative image paths in the CSVs")
    ap.add_argument("--path-col")
    ap.add_argument("--label-col")
    ap.add_argument("--conf", type=float, default=0.25, help="Detector confidence threshold")
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--pad", type=float, default=0.10, help="Box padding fraction before cropping")
    ap.add_argument("--limit", type=int, default=0, help="Only evaluate first N images (smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="e2e_results")
    ap.add_argument("--demo-images")
    ap.add_argument("--demo-out", default="e2e_demo")
    ap.add_argument("--demo-n", type=int, default=12)
    args = ap.parse_args()

    from ultralytics import YOLO

    device = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, classes, img_size = load_classifier(args, device)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    print(f"Classes: {len(classes)} (index order read from the checkpoint)")

    # Identical to get_val_transform() in train_insect204.py
    tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    det = YOLO(args.detector)

    if args.demo_images:
        run_demo(args, det, model, tf, device, classes)
        if not args.test_csv:
            return

    if not args.test_csv:
        sys.exit("Provide --test-csv (or use --demo-images only).")
    samples = read_csv_samples(args.test_csv, args.path_col, args.label_col, args.data_root)
    samples = [(p, l) for p, l in samples if l in cls_to_idx]
    if args.limit:
        samples = samples[:args.limit]
    print(f"Evaluating {len(samples)} test images on {device} ...")

    # Warm-up so first-call overhead does not pollute latency
    warm = Image.open(samples[0][0]).convert("RGB")
    for _ in range(5):
        detect_best_box(det, warm, args.conf, args.iou, args.imgsz, args.pad)
        classify(model, tf, warm, device)

    rows = []
    t_det, t_cls_crop, t_cls_full = [], [], []
    for n, (path, label) in enumerate(samples, 1):
        if n % 500 == 0:
            print(f"  {n}/{len(samples)}")
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"  skipped unreadable image {path}: {e}")
            continue
        y = cls_to_idx[label]

        # A. classifier on full image
        sync(device); t0 = time.perf_counter()
        idx_full, _ = classify(model, tf, img, device)
        sync(device); t_cls_full.append(time.perf_counter() - t0)

        # B. detect -> crop -> classify
        sync(device); t0 = time.perf_counter()
        found = detect_best_box(det, img, args.conf, args.iou, args.imgsz, args.pad)
        sync(device); t1 = time.perf_counter()
        t_det.append(t1 - t0)
        if found:
            box, dconf = found
            idx_crop, _ = classify(model, tf, img.crop(box), device)
        else:
            box, dconf = None, 0.0
            idx_crop, _ = classify(model, tf, img, device)  # fallback to full image
        sync(device); t_cls_crop.append(time.perf_counter() - t1)

        rows.append({
            "path": str(path), "true": label,
            "pred_full": classes[idx_full[0]], "pred_cascade": classes[idx_crop[0]],
            "top5_full_hit": int(y in idx_full), "top5_cascade_hit": int(y in idx_crop),
            "detected": int(found is not None), "det_conf": round(dconf, 4),
        })

    # ---- Write per-image results
    with open(out_dir / "per_image_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    y_true = [r["true"] for r in rows]
    full = metrics(y_true, [r["pred_full"] for r in rows], [r["top5_full_hit"] for r in rows])
    casc = metrics(y_true, [r["pred_cascade"] for r in rows], [r["top5_cascade_hit"] for r in rows])
    det_rows = [r for r in rows if r["detected"]]
    det_rate = len(det_rows) / len(rows)
    sub_full = metrics([r["true"] for r in det_rows], [r["pred_full"] for r in det_rows]) if det_rows else {}
    sub_casc = metrics([r["true"] for r in det_rows], [r["pred_cascade"] for r in det_rows]) if det_rows else {}

    ms = lambda xs: 1000 * statistics.median(xs)
    lat = {
        "detector_ms_median": ms(t_det),
        "classifier_on_crop_ms_median": ms(t_cls_crop),  # includes crop + classify (+ fallback)
        "classifier_full_image_ms_median": ms(t_cls_full),
        "pipeline_ms_median": ms([a + b for a, b in zip(t_det, t_cls_crop)]),
    }
    lat["pipeline_fps"] = 1000 / lat["pipeline_ms_median"]

    summary = {"settings": vars(args), "n_images": len(rows), "detection_rate": det_rate,
               "classifier_full_image": full, "cascade_detect_crop_classify": casc,
               "detected_subset_full_image": sub_full, "detected_subset_cascade": sub_casc,
               "latency": lat}
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    # ---- Console report
    chance = 1 / len(classes)
    print("\n" + "=" * 78)
    print("SANITY AUDIT (classifier on full images)")
    print("=" * 78)
    print(f"  Chance level (1/{len(classes)})        : {pct(chance)}")
    print(f"  Top-1 accuracy                : {pct(full['top1'])}")
    print(f"  Weighted recall               : {pct(full['weighted_recall'])}   (must equal Top-1)")
    print(f"  Weighted F1                   : {pct(full['weighted_f1'])}")
    print(f"  Macro F1                      : {pct(full['macro_f1'])}")
    print(f"  Distinct classes predicted    : {full['distinct_predicted_classes']} of {len(classes)}")
    if abs(full["weighted_recall"] - full["top1"]) > 1e-6:
        print("  !! weighted recall != Top-1: metric code is inconsistent.")
    if full["top1"] < 3 * chance:
        print("  !! Top-1 is near chance. Check: weights actually loaded (no key-mismatch warning above),"
              "\n     class index order matches training, and preprocessing matches datasets/transforms.py."
              "\n     Do NOT report end-to-end numbers until this is resolved.")
    if abs(full["weighted_f1"] - full["top1"]) > 0.15:
        print("  !! Weighted F1 and Top-1 differ by >15 points. These rarely diverge that far on one set of"
              "\n     predictions. Recompute both from the same saved predictions.")

    print("\n" + "=" * 78)
    print("END-TO-END RESULTS")
    print("=" * 78)
    print(f"  Images evaluated              : {len(rows)}")
    print(f"  Detector found a pest         : {pct(det_rate)}  (conf >= {args.conf})")
    print(f"  {'':30s}{'Top-1':>10s}{'Top-5':>10s}{'MacroF1':>10s}{'WtdF1':>10s}")
    print(f"  {'Classifier, full image':30s}{pct(full['top1']):>10s}{pct(full['top5']):>10s}"
          f"{pct(full['macro_f1']):>10s}{pct(full['weighted_f1']):>10s}")
    print(f"  {'Cascade (detect->crop->cls)':30s}{pct(casc['top1']):>10s}{pct(casc['top5']):>10s}"
          f"{pct(casc['macro_f1']):>10s}{pct(casc['weighted_f1']):>10s}")
    if det_rows:
        print(f"\n  On the {len(det_rows)} images where a box was found:")
        print(f"    full image Top-1 {pct(sub_full['top1'])}  ->  cropped Top-1 {pct(sub_casc['top1'])}")
    print("\n  Latency (median per image, ms):")
    print(f"    detector            {lat['detector_ms_median']:.1f}")
    print(f"    crop + classifier   {lat['classifier_on_crop_ms_median']:.1f}")
    print(f"    full pipeline       {lat['pipeline_ms_median']:.1f}  ({lat['pipeline_fps']:.1f} FPS)")
    print(f"\nSaved: {out_dir.resolve() / 'summary.json'}")
    print(f"       {out_dir.resolve() / 'per_image_predictions.csv'}")


if __name__ == "__main__":
    main()
