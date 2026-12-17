"""
DermAI - Açık Kaynaklı Yüz ve Cilt Veri Setleri ile CNN Eğitim ve ONNX Aktarım Betiği
===================================================================================
Desteklenen Veri Seti İş Akışları:
1. Hazır ImageFolder veri setini train/val/test olarak bölme:
   python train_cnn.py --split-from C:/datasets/DermNet_raw --data-dir ./dataset

2. CSV etiketli açık kaynak veri setini (ör. Fitzpatrick17k, HAM10000, ISIC) dönüştürme:
   python train_cnn.py --csv-metadata metadata.csv --image-dir ./images --image-col md5hash --label-col label --data-dir ./dataset

3. Eğitim + Doğrulama + ONNX Dışa Aktarım:
   python train_cnn.py --data-dir ./dataset --arch mobilenet_v3_small --epochs 20 --batch-size 32

4. Veri seti indirmeden uçtan uca pipeline doğrulama (sentetik örneklerle hızlı test):
   python train_cnn.py --create-sample-dataset --epochs 2
"""

import argparse
import json
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# Türkçe sınıf etiket eşlemesi (açık kaynak veri setlerindeki yaygın sınıf adları)
DEFAULT_TURKISH_LABELS = {
    "healthy": "Sağlıklı / Normal Cilt",
    "healthy_clear": "Sağlıklı / Normal Cilt",
    "normal": "Sağlıklı / Normal Cilt",
    "clear": "Sağlıklı / Normal Cilt",
    "acne": "Akne / Sivilce",
    "acne_blemish": "Akne / Sivilce ve Enflamasyon",
    "acne_and_rosacea": "Akne ve Rosacea",
    "rosacea": "Rosacea / Kızarıklık",
    "eczema": "Egzema / Dermatit",
    "eczema_erythema": "Egzema / Eritem",
    "atopic_dermatitis": "Atopik Dermatit / Egzema",
    "psoriasis": "Sedef / Psoriasis",
    "hyperpigmentation": "Hiperpigmentasyon / Güneş Lekesi",
    "melasma": "Melazma / Pigment Lekesi",
    "pigment": "Pigmentasyon / Leke",
    "lentigo": "Solar Lentigo / Yaşlılık Lekesi",
    "wrinkles": "Kırışıklık / Elastikiyet Kaybı",
    "wrinkles_aging": "Kırışıklık / Yaşlanma Belirtisi",
    "dark_circles": "Göz Altı Morluğu / Koyu Halka",
    "oily": "Yağlı Cilt",
    "dry": "Kuru Cilt",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def to_turkish_label(class_name: str) -> str:
    key = class_name.strip().lower().replace(" ", "_").replace("-", "_")
    return DEFAULT_TURKISH_LABELS.get(key, class_name.replace("_", " ").title())


def prepare_split_from_folder(
    source_dir: str,
    target_dir: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    """Ham ImageFolder veri setini sınıflara göre dengeli (stratified) train/val/test klasörlerine böler."""
    src = Path(source_dir)
    dst = Path(target_dir)
    if not src.exists():
        raise FileNotFoundError(f"Kaynak veri seti klasörü bulunamadı: {src}")

    rng = random.Random(seed)
    class_dirs = [d for d in sorted(src.iterdir()) if d.is_dir()]
    if not class_dirs:
        raise ValueError(f"Kaynak klasörde sınıf alt klasörü bulunamadı: {src}")

    for split in ("train", "val", "test"):
        (dst / split).mkdir(parents=True, exist_ok=True)

    total_copied = 0
    for cdir in class_dirs:
        files = [f for f in cdir.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        if not files:
            continue
        rng.shuffle(files)
        n = len(files)
        n_test = max(1, int(n * test_ratio)) if n >= 5 else 0
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
        n_train = max(1, n - n_val - n_test)

        splits = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }
        for split_name, split_files in splits.items():
            out_cls = dst / split_name / cdir.name
            out_cls.mkdir(parents=True, exist_ok=True)
            for idx, fpath in enumerate(split_files):
                shutil.copy2(fpath, out_cls / f"{cdir.name}_{idx}{fpath.suffix.lower()}")
                total_copied += 1

    print(f"[Dataset] Toplam {total_copied} görsel '{dst}' altında train/val/test olarak bölündü.")


def prepare_split_from_csv(
    csv_path: str,
    image_dir: str,
    target_dir: str,
    image_col: str,
    label_col: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    """CSV metadata dosyası (ör. HAM10000, Fitzpatrick17k) üzerinden train/val/test klasörleri üretir."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    if image_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"CSV içinde '{image_col}' veya '{label_col}' kolonu yok. Mevcutlar: {list(df.columns)}"
        )

    img_root = Path(image_dir)
    # Görsel adlarını uzantılı/uzantısız indeksle
    file_index = {}
    for f in img_root.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
            file_index[f.name] = f
            file_index[f.stem] = f

    grouped: dict[str, list[Path]] = {}
    for _, row in df.iterrows():
        img_key = str(row[image_col]).strip()
        lbl = str(row[label_col]).strip().replace(" ", "_").replace("/", "_")
        matched = file_index.get(img_key)
        if matched is not None and lbl and lbl.lower() != "nan":
            grouped.setdefault(lbl, []).append(matched)

    if not grouped:
        raise ValueError("CSV ile eşleşen hiçbir görsel bulunamadı.")

    dst = Path(target_dir)
    rng = random.Random(seed)
    total = 0
    for lbl, paths in grouped.items():
        rng.shuffle(paths)
        n = len(paths)
        n_test = max(1, int(n * test_ratio)) if n >= 5 else 0
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
        n_train = max(1, n - n_val - n_test)
        split_map = {
            "train": paths[:n_train],
            "val": paths[n_train : n_train + n_val],
            "test": paths[n_train + n_val :],
        }
        for s_name, s_files in split_map.items():
            out_dir = dst / s_name / lbl
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, src_f in enumerate(s_files):
                shutil.copy2(src_f, out_dir / f"{idx}_{src_f.name}")
                total += 1

    print(f"[Dataset-CSV] {len(grouped)} sınıf, toplam {total} görsel '{dst}' klasörüne aktarıldı.")


def create_sample_dataset(target_dir: str, per_class_train: int = 16, per_class_val: int = 6) -> None:
    """Pipeline'ı hızlıca test etmek için sentetik 4 sınıflı örnek cilt veri seti üretir."""
    dst = Path(target_dir)
    classes = {
        "healthy_clear": (165, 192, 232),
        "eczema_erythema": (145, 145, 245),
        "hyperpigmentation": (95, 125, 165),
        "acne_blemish": (150, 160, 235),
    }
    rng = np.random.default_rng(42)

    for split, count in (("train", per_class_train), ("val", per_class_val)):
        for cls_name, base_bgr in classes.items():
            cdir = dst / split / cls_name
            cdir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                img = np.full((224, 224, 3), base_bgr, dtype=np.int16)
                noise = rng.integers(-12, 13, size=(224, 224, 3))
                img = np.clip(img + noise, 0, 255).astype(np.uint8)
                if cls_name == "eczema_erythema":
                    cv2.circle(img, (112, 112), 45, (110, 105, 245), -1)
                elif cls_name == "hyperpigmentation":
                    for _ in range(5):
                        cx, cy = int(rng.integers(50, 175)), int(rng.integers(50, 175))
                        cv2.circle(img, (cx, cy), 12, (60, 85, 120), -1)
                elif cls_name == "acne_blemish":
                    for _ in range(7):
                        cx, cy = int(rng.integers(45, 180)), int(rng.integers(45, 180))
                        cv2.circle(img, (cx, cy), 7, (80, 75, 240), -1)
                cv2.imwrite(str(cdir / f"sample_{i}.jpg"), img)

    print(f"[SampleDataset] Örnek 4 sınıflı veri seti '{dst}' konumunda oluşturuldu.")


def build_cnn_model(arch: str, num_classes: int, pretrained: bool = True):
    """Seçilen mimariye göre PyTorch CNN sınıflandırıcı modelini oluşturur."""
    import torch.nn as nn
    from torchvision import models

    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if arch == "custom_cnn":
        # Sıfırdan 4 bloklu hafif özel CNN mimarisi
        class CustomSkinCNN(nn.Module):
            def __init__(self, n_cls: int):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 32, kernel_size=3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(128, 256, kernel_size=3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d((1, 1)),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Dropout(0.3),
                    nn.Linear(256, n_cls),
                )

            def forward(self, x):
                return self.classifier(self.features(x))

        return CustomSkinCNN(num_classes)

    raise ValueError(f"Desteklenmeyen mimari: {arch}")


def compute_metrics(y_true: list[int], y_pred: list[int], num_classes: int) -> dict:
    """Accuracy, Macro F1 ve Karmaşıklık Matrisi (Confusion Matrix) hesaplar."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    total = max(1, int(cm.sum()))
    accuracy = float(np.trace(cm) / total)

    f1_scores = []
    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1_scores)), 4),
        "confusion_matrix": cm.tolist(),
    }


def train_and_export(args: argparse.Namespace) -> None:
    """PyTorch CNN modelini eğitir, doğrular ve ONNX formatında kaydeder."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    data_root = Path(args.data_dir)
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"'{data_root}' içinde 'train' ve 'val' klasörleri bulunamadı. "
            "Önce --split-from, --csv-metadata veya --create-sample-dataset kullanın."
        )

    input_size = args.img_size
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(str(val_dir), transform=eval_tf)
    class_names = train_ds.classes
    num_classes = len(class_names)

    if num_classes < 2:
        raise ValueError(f"Sınıflandırma için en az 2 sınıf gereklidir; bulunan: {class_names}")

    # Dengesiz dermatoloji veri setleri için ters frekans sınıf ağırlıkları
    counts = Counter(train_ds.targets)
    total_samples = len(train_ds.targets)
    class_weights = torch.tensor(
        [total_samples / (num_classes * max(1, counts[i])) for i in range(num_classes)],
        dtype=torch.float32,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Train] Cihaz: {device} | Mimari: {args.arch} | Sınıflar ({num_classes}): {class_names}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_cnn_model(args.arch, num_classes=num_classes, pretrained=not args.no_pretrained)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_pt_path = out_dir / "skin_cnn_best.pt"

    best_f1 = -1.0
    best_metrics = {"accuracy": 0.0, "macro_f1": 0.0}
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * imgs.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_ds))

        # Doğrulama
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                preds = torch.argmax(model(imgs), dim=1).cpu().tolist()
                y_pred.extend(preds)
                y_true.extend(labels.tolist())

        metrics = compute_metrics(y_true, y_pred, num_classes)
        elapsed = time.time() - t0
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
        })
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {train_loss:.4f} | "
            f"Val Acc: {metrics['accuracy']*100:.2f}% | Val F1: {metrics['macro_f1']:.4f} ({elapsed:.1f}s)"
        )

        if metrics["macro_f1"] >= best_f1:
            best_f1 = metrics["macro_f1"]
            best_metrics = metrics
            torch.save(model.state_dict(), best_pt_path)

    # En iyi ağırlıkları yükle ve test seti varsa değerlendir
    model.load_state_dict(torch.load(best_pt_path, map_location=device))
    model.eval()

    test_metrics = None
    if test_dir.exists() and any(test_dir.iterdir()):
        test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tf)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        yt, yp = [], []
        with torch.no_grad():
            for imgs, labels in test_loader:
                preds = torch.argmax(model(imgs.to(device)), dim=1).cpu().tolist()
                yp.extend(preds)
                yt.extend(labels.tolist())
        test_metrics = compute_metrics(yt, yp, num_classes)
        print(f"[Test] Accuracy: {test_metrics['accuracy']*100:.2f}% | Macro F1: {test_metrics['macro_f1']:.4f}")

    # ONNX Dışa Aktarım (FastAPI servisi doğrudan skin_cnn.onnx dosyasını kullanır)
    onnx_path = out_dir / "skin_cnn.onnx"
    model_cpu = model.to("cpu").eval()
    dummy_input = torch.randn(1, 3, input_size, input_size)
    torch.onnx.export(
        model_cpu,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    meta = {
        "architecture": args.arch,
        "input_size": input_size,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "class_names": class_names,
        "turkish_labels": {c: to_turkish_label(c) for c in class_names},
        "val_accuracy": best_metrics["accuracy"],
        "val_macro_f1": best_metrics["macro_f1"],
        "test_metrics": test_metrics,
    }
    meta_path = out_dir / "skin_cnn_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"\n[Tamamlandı] ONNX modeli kaydedildi: {onnx_path}")
    print(f"[Tamamlandı] Model metaverisi kaydedildi: {meta_path}")


def parse_args() -> argparse.Namespace:
    default_out = str(Path(__file__).resolve().parent / "models")
    parser = argparse.ArgumentParser(description="DermAI PyTorch CNN Eğitim & ONNX Aktarım Aracı")
    parser.add_argument("--data-dir", type=str, default="./dataset", help="train/val/test içeren veri seti kökü")
    parser.add_argument("--output-dir", type=str, default=default_out, help="Model çıktı klasörü (ai_service/models)")
    parser.add_argument("--split-from", type=str, default=None, help="Sınıf klasörlerinden oluşan ham ImageFolder yolu")
    parser.add_argument("--csv-metadata", type=str, default=None, help="CSV etiket dosyası (HAM10000 / Fitzpatrick17k)")
    parser.add_argument("--image-dir", type=str, default=None, help="--csv-metadata ile kullanılacak görsel klasörü")
    parser.add_argument("--image-col", type=str, default="image_id", help="CSV görsel adı/ID kolonu")
    parser.add_argument("--label-col", type=str, default="dx", help="CSV sınıf etiketi kolonu")
    parser.add_argument("--create-sample-dataset", action="store_true", help="Hızlı test için sentetik örnek veri seti oluştur")
    parser.add_argument(
        "--arch",
        type=str,
        default="mobilenet_v3_small",
        choices=["mobilenet_v3_small", "resnet18", "efficientnet_b0", "custom_cnn"],
        help="CNN mimarisi",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Eğitim epoch sayısı")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch boyutu")
    parser.add_argument("--img-size", type=int, default=224, help="CNN giriş görsel boyutu")
    parser.add_argument("--lr", type=float, default=3e-4, help="Öğrenme oranı (Learning rate)")
    parser.add_argument("--no-pretrained", action="store_true", help="ImageNet ön-eğitimli ağırlık kullanma")
    parser.add_argument("--cpu", action="store_true", help="CUDA varsa bile CPU kullan")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.create_sample_dataset:
        create_sample_dataset(args.data_dir)
    elif args.split_from:
        prepare_split_from_folder(args.split_from, args.data_dir)
    elif args.csv_metadata:
        if not args.image_dir:
            raise ValueError("--csv-metadata kullanıldığında --image-dir zorunludur.")
        prepare_split_from_csv(
            args.csv_metadata, args.image_dir, args.data_dir, args.image_col, args.label_col
        )

    train_and_export(args)


if __name__ == "__main__":
    main()
