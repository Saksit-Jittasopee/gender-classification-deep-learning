import copy
import os
import random
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms


SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "train")
PROTOTXT_PATH = os.path.join(BASE_DIR, "deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(BASE_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "men_women_mobilenet.pth")
PLOT_SAVE_PATH = os.path.join(BASE_DIR, "images", "model_accuracy_loss.png")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_face_crops(dataset_dir, prototxt_path, caffemodel_path, conf_threshold=0.5):
    """Extract face crops from dataset/train using the same OpenCV DNN detector used at inference."""
    net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)
    classes = ["men", "women"]
    samples = []  # list of (PIL.Image, label)
    stats = {c: {"total": 0, "face_found": 0, "skipped": 0} for c in classes}

    for label, cls_name in enumerate(classes):
        cls_dir = os.path.join(dataset_dir, cls_name)
        files = sorted(os.listdir(cls_dir))
        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            if not os.path.isfile(fpath):
                continue
            stats[cls_name]["total"] += 1
            try:
                pil_img = Image.open(fpath).convert("RGB")
            except Exception:
                stats[cls_name]["skipped"] += 1
                continue

            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            h, w = img_bgr.shape[:2]
            if h < 20 or w < 20:
                stats[cls_name]["skipped"] += 1
                continue

            blob = cv2.dnn.blobFromImage(
                cv2.resize(img_bgr, (300, 300)),
                1.0,
                (300, 300),
                (104.0, 177.0, 123.0),
            )
            net.setInput(blob)
            detections = net.forward()

            best_idx = int(np.argmax(detections[0, 0, :, 2]))
            best_conf = float(detections[0, 0, best_idx, 2])

            if best_conf >= conf_threshold:
                box = detections[0, 0, best_idx, 3:7] * np.array([w, h, w, h])
                startX, startY, endX, endY = box.astype("int")

                pad_w = int((endX - startX) * 0.15)
                pad_h = int((endY - startY) * 0.22)
                startX = max(0, startX - pad_w)
                startY = max(0, startY - pad_h)
                endX = min(w, endX + pad_w)
                endY = min(h, endY + pad_h)

                roi = img_bgr[startY:endY, startX:endX]
                if roi.size > 0 and roi.shape[0] >= 20 and roi.shape[1] >= 20:
                    face_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    face_pil = Image.fromarray(face_rgb).resize((256, 256), Image.BILINEAR)
                    samples.append((face_pil, label))
                    stats[cls_name]["face_found"] += 1
                    continue

            stats[cls_name]["skipped"] += 1

    return samples, stats


def stratified_split(samples, val_ratio=0.2, seed=SEED):
    rng = random.Random(seed)
    by_class = {0: [], 1: []}
    for s in samples:
        by_class[s[1]].append(s)

    train_samples, val_samples = [], []
    for cls_idx, cls_list in by_class.items():
        rng.shuffle(cls_list)
        val_n = int(len(cls_list) * val_ratio)
        val_samples.extend(cls_list[:val_n])
        train_samples.extend(cls_list[val_n:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


class FaceCropDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def evaluate(model, loader, criterion, device, use_tta=False):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    cls_correct = [0, 0]
    cls_total = [0, 0]

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            if use_tta:
                outputs_flip = model(torch.flip(images, dims=[3]))
                outputs = (outputs + outputs_flip) / 2.0

            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            for c in (0, 1):
                mask = labels == c
                cls_total[c] += mask.sum().item()
                cls_correct[c] += (preds[mask] == c).sum().item()

    avg_loss = total_loss / max(1, total)
    overall_acc = correct / max(1, total)
    men_acc = cls_correct[0] / max(1, cls_total[0])
    women_acc = cls_correct[1] / max(1, cls_total[1])
    balanced_acc = 0.5 * (men_acc + women_acc)
    return avg_loss, overall_acc, men_acc, women_acc, balanced_acc


def train():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    t0 = time.time()
    print("Extracting face crops from dataset/train...")
    samples, stats = extract_face_crops(DATASET_DIR, PROTOTXT_PATH, CAFFEMODEL_PATH)
    for cls_name, st in stats.items():
        print(f"  {cls_name}: total={st['total']}, face_found={st['face_found']}, skipped={st['skipped']}")
    print(f"Extracted {len(samples)} face crops in {time.time() - t0:.1f}s")

    train_samples, val_samples = stratified_split(samples, val_ratio=0.2, seed=SEED)
    print(f"Train samples: {len(train_samples)} | Val samples: {len(val_samples)}")

    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = FaceCropDataset(train_samples, transform=train_transforms)
    val_dataset = FaceCropDataset(val_samples, transform=val_transforms)

    # Balance class sampling during training
    train_labels = [lbl for _, lbl in train_samples]
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[lbl] for lbl in train_labels]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(train_samples),
        replacement=True,
    )

    train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # Build MobileNetV2 (same classifier structure so existing code stays compatible)
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.last_channel, 2),
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_bal_acc": []}
    best_bal_acc = 0.0
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())

    # Stage 1: Warmup classifier head (freeze backbone)
    warmup_epochs = 4
    finetune_epochs = 12
    total_epochs = warmup_epochs + finetune_epochs

    for param in model.features.parameters():
        param.requires_grad = False

    optimizer = optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(total_epochs):
        if epoch == warmup_epochs:
            print("\n--- Unfreezing upper MobileNetV2 blocks (features[10:]) for fine-tuning ---")
            for idx in range(10, len(model.features)):
                for param in model.features[idx].parameters():
                    param.requires_grad = True
            optimizer = optim.AdamW(
                [
                    {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": 1.5e-4},
                    {"params": model.classifier.parameters(), "lr": 5e-4},
                ],
                weight_decay=1e-4,
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=finetune_epochs, eta_min=1e-6)

        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        if epoch >= warmup_epochs:
            scheduler.step()

        train_loss = running_loss / max(1, total_train)
        train_acc = correct_train / max(1, total_train)

        val_loss, val_acc, men_acc, women_acc, bal_acc = evaluate(
            model, val_loader, criterion, device, use_tta=True
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_bal_acc"].append(bal_acc)

        is_best = (bal_acc > best_bal_acc) or (abs(bal_acc - best_bal_acc) < 1e-4 and val_loss < best_val_loss)
        marker = ""
        if is_best:
            best_bal_acc = bal_acc
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            marker = "  <-- best"

        print(
            f"Epoch {epoch+1:02d}/{total_epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%, "
            f"Men: {men_acc*100:.1f}%, Women: {women_acc*100:.1f}%, Bal: {bal_acc*100:.2f}%{marker}"
        )

    # Restore best weights & save
    model.load_state_dict(best_weights)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\nSaved best model to '{MODEL_SAVE_PATH}' (Best Balanced Val Acc: {best_bal_acc*100:.2f}%)")

    # Final evaluation without and with TTA
    _, acc_no_tta, men_no, women_no, bal_no = evaluate(model, val_loader, criterion, device, use_tta=False)
    _, acc_tta, men_tta, women_tta, bal_tta = evaluate(model, val_loader, criterion, device, use_tta=True)
    print(f"Final Val (No TTA): Overall={acc_no_tta*100:.2f}%, Men={men_no*100:.2f}%, Women={women_no*100:.2f}%, Balanced={bal_no*100:.2f}%")
    print(f"Final Val (TTA):    Overall={acc_tta*100:.2f}%, Men={men_tta*100:.2f}%, Women={women_tta*100:.2f}%, Balanced={bal_tta*100:.2f}%")

    # Save accuracy & loss plot
    os.makedirs(os.path.dirname(PLOT_SAVE_PATH), exist_ok=True)
    epochs_range = range(1, total_epochs + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, [a * 100 for a in history["train_acc"]], label="Train Acc")
    plt.plot(epochs_range, [a * 100 for a in history["val_acc"]], label="Val Acc")
    plt.plot(epochs_range, [a * 100 for a in history["val_bal_acc"]], label="Val Balanced Acc", linestyle="--")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history["train_loss"], label="Train Loss")
    plt.plot(epochs_range, history["val_loss"], label="Val Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_SAVE_PATH, dpi=150)
    plt.close()
    print(f"Saved training plot to '{PLOT_SAVE_PATH}'")


if __name__ == "__main__":
    train()
