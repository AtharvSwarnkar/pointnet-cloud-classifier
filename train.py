"""Train PointNet with a fixed stratified validation split, then evaluate once."""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from cloud_io import preprocess
from dataset import DATA, ROOT, load_split, stratified_split
from model import PointNet, classification_loss


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def augment(points):
    points = points.clone()
    batch = len(points)
    angle = torch.rand(batch, device=points.device) * 2 * torch.pi
    c, s = angle.cos(), angle.sin()
    x, z = points[:, :, 0].clone(), points[:, :, 2].clone()
    points[:, :, 0] = x * c[:, None] + z * s[:, None]
    points[:, :, 2] = -x * s[:, None] + z * c[:, None]
    points *= 0.8 + 0.4 * torch.rand(batch, 1, 3, device=points.device)
    points += (torch.rand(batch, 1, 3, device=points.device) - 0.5) * 0.1
    points += (torch.randn_like(points) * 0.008).clamp(-0.03, 0.03)
    mask = torch.rand(batch, points.shape[1], device=points.device) < torch.rand(batch, 1, device=points.device) * 0.15
    points[mask] = points[:, :1, :].expand_as(points)[mask]
    return points


@torch.inference_mode()
def evaluate(model, points, labels, batch_size=64):
    model.eval()
    predictions = []
    loss_sum = 0.0
    for start in range(0, len(points), batch_size):
        logits, _ = model(points[start:start + batch_size])
        target = labels[start:start + batch_size]
        loss_sum += torch.nn.functional.cross_entropy(logits, target, reduction="sum").item()
        predictions.append(logits.argmax(1).cpu().numpy())
    predictions = np.concatenate(predictions)
    actual = labels.cpu().numpy()
    return float((predictions == actual).mean()), loss_sum / len(actual), predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "pointnet")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    classes = DATA.joinpath("shape_names.txt").read_text().splitlines()
    raw, labels = load_split("train")
    train_ids, val_ids = stratified_split(labels, args.seed)
    np.savez(args.output / "split_indices.npz", train=train_ids, validation=val_ids)
    # Preload into GPU memory to avoid Windows worker-process overhead.
    centered = raw - raw.mean(1, keepdims=True)
    centered /= np.linalg.norm(centered, axis=2).max(1)[:, None, None]
    train_x = torch.from_numpy(centered[train_ids]).to(device)
    train_y = torch.from_numpy(labels[train_ids]).to(device)
    val_x = torch.from_numpy(np.stack([preprocess(p, args.points) for p in raw[val_ids]])).to(device)
    val_y = torch.from_numpy(labels[val_ids]).to(device)
    del centered, raw
    model = PointNet(len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00002)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    metadata = {
        "architecture": "PointNet with input and feature T-Nets", "classes": classes,
        "points": args.points, "seed": args.seed, "train_samples": len(train_ids),
        "validation_samples": len(val_ids), "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "torch": str(torch.__version__), "batch_size": args.batch_size,
        "requested_epochs": args.epochs, "normalization": "centroid and maximum radius",
    }
    save_json(args.output / "config.json", metadata)
    print(json.dumps(metadata), flush=True)
    history, best, stale = [], -1.0, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        tick = time.perf_counter()
        model.train()
        permutation = torch.randperm(len(train_x), device=device)
        correct = torch.zeros((), device=device)
        loss_total = torch.zeros((), device=device)
        for indices in permutation.split(args.batch_size):
            if len(indices) < 2:
                continue
            sample = torch.randperm(train_x.shape[1], device=device)[:args.points]
            points = augment(train_x[indices][:, sample])
            target = train_y[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits, transform = model(points)
                loss = classification_loss(logits, target, transform)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            correct += (logits.argmax(1) == target).sum().detach()
            loss_total += loss.detach() * len(indices)
        validation_accuracy, validation_loss, _ = evaluate(model, val_x, val_y)
        row = {"epoch": epoch, "train_loss": loss_total.item() / len(train_x),
               "train_accuracy": correct.item() / len(train_x),
               "validation_accuracy": validation_accuracy, "validation_loss": validation_loss,
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - tick}
        history.append(row)
        if validation_accuracy > best:
            best, stale = validation_accuracy, 0
            checkpoint = {"state_dict": model.state_dict(), **metadata,
                          "epoch": epoch, "validation_accuracy": best}
            temporary = args.output / "best.tmp"
            torch.save(checkpoint, temporary)
            os.replace(temporary, args.output / "best.pt")
        else:
            stale += 1
        save_json(args.output / "history.json", history)
        save_json(args.output / "status.json", {"status": "training", **row,
                  "best_validation_accuracy": best, "elapsed_seconds": time.perf_counter() - started})
        print(f"Epoch {epoch:03d}: train={row['train_accuracy']:.3%} val={validation_accuracy:.3%} "
              f"best={best:.3%} loss={row['train_loss']:.4f} time={row['seconds']:.1f}s", flush=True)
        scheduler.step()
        if epoch >= 40 and stale >= args.patience:
            break
    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test_raw, test_labels = load_split("test")
    test_x = torch.from_numpy(np.stack([preprocess(p, args.points) for p in test_raw])).to(device)
    test_y = torch.from_numpy(test_labels).to(device)
    test_accuracy, test_loss, predictions = evaluate(model, test_x, test_y)
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (test_labels, predictions), 1)
    per_class = []
    for i, name in enumerate(classes):
        tp = int(confusion[i, i])
        precision = tp / max(int(confusion[:, i].sum()), 1)
        recall = tp / max(int(confusion[i].sum()), 1)
        per_class.append({"class": name, "support": int(confusion[i].sum()),
                          "precision": precision, "recall": recall,
                          "f1": 2 * precision * recall / max(precision + recall, 1e-12)})
    with (args.output / "per_class_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)
    np.save(args.output / "confusion_matrix.npy", confusion)
    with (args.output / "test_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_index", "ground_truth", "prediction", "correct"])
        for i, (actual, predicted) in enumerate(zip(test_labels, predictions)):
            writer.writerow([i, classes[int(actual)], classes[int(predicted)], int(actual == predicted)])
    # PointNet's aggregation should be invariant to order for identical sampled points.
    model.eval()
    with torch.inference_mode():
        original = model(test_x[:8])[0]
        reordered = model(test_x[:8, torch.randperm(args.points, device=device)])[0]
        order_error = float((original - reordered).abs().max().item())
        for _ in range(5):
            model(test_x[:1])
        if device.type == "cuda":
            torch.cuda.synchronize()
        tick = time.perf_counter()
        for _ in range(50):
            model(test_x[:1])
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - tick) * 1000 / 50
    metrics = {"test_accuracy": test_accuracy, "test_loss": test_loss,
               "mean_class_accuracy": float(np.mean([r["recall"] for r in per_class])),
               "macro_f1": float(np.mean([r["f1"] for r in per_class])),
               "majority_class_baseline": float(np.bincount(test_labels).max() / len(test_labels)),
               "best_epoch": checkpoint["epoch"], "epochs_completed": len(history),
               "best_validation_accuracy": best, "test_samples": len(test_labels),
               "point_order_max_logit_difference": order_error,
               "batch1_forward_latency_ms": latency_ms, "device": str(device),
               "training_seconds": time.perf_counter() - started}
    save_json(args.output / "metrics.json", metrics)
    save_json(args.output / "status.json", {"status": "completed", **metrics})
    print("FINAL " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
