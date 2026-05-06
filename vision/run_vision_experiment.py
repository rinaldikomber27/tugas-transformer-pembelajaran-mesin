import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import torchvision
import torchvision.transforms as transforms

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from tqdm import tqdm


# ============================================================
# 1. KONFIGURASI
# ============================================================

SEED = 42

TRAIN_SIZE = 10000
TEST_SIZE = 2000

BATCH_SIZE = 64
NUM_EPOCHS = 5

IMG_SIZE = 28
NUM_CLASSES = 10

OUTPUT_DIR = "outputs"
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
CM_DIR = os.path.join(OUTPUT_DIR, "confusion_matrix")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(CM_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


# ============================================================
# 2. LOAD DATASET FASHION-MNIST
# ============================================================

def get_fashion_mnist_loaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_full = torchvision.datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_full = torchvision.datasets.FashionMNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    train_indices = list(range(TRAIN_SIZE))
    test_indices = list(range(TEST_SIZE))

    train_dataset = Subset(train_full, train_indices)
    test_dataset = Subset(test_full, test_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    return train_loader, test_loader, test_dataset


# ============================================================
# 3. MODEL UTAMA: VISION TRANSFORMER SEDERHANA
# ============================================================

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=28, patch_size=4, in_channels=1, embed_dim=128):
        super().__init__()

        assert img_size % patch_size == 0, "img_size harus habis dibagi patch_size"

        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size=28,
        patch_size=4,
        in_channels=1,
        num_classes=10,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        ff_dim=256,
        dropout=0.2
    ):
        super().__init__()

        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim
        )

        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        batch_size = x.size(0)

        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embedding

        x = self.transformer_encoder(x)

        cls_output = x[:, 0]

        logits = self.classifier(self.dropout(cls_output))

        return logits


# ============================================================
# 4. MODEL PEMBANDING 1: CNN SEDERHANA
# ============================================================

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# 5. MODEL PEMBANDING 2: MLP SEDERHANA
# ============================================================

class SimpleMLP(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)


# ============================================================
# 6. UTILITAS TRAINING DAN EVALUASI
# ============================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, dataloader, criterion, optimizer):
    model.train()

    total_loss = 0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)

    return avg_loss, acc


def evaluate(model, dataloader, criterion):
    model.eval()

    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)

    return avg_loss, acc, all_labels, all_preds


def plot_history(history, model_name):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["test_loss"], label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss - {model_name}")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(PLOT_DIR, f"{model_name}_loss.png"), dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(epochs, history["train_acc"], label="Train Accuracy")
    plt.plot(epochs, history["test_acc"], label="Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy - {model_name}")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(PLOT_DIR, f"{model_name}_accuracy.png"), dpi=300, bbox_inches="tight")
    plt.close()


def save_confusion_matrix(labels, preds, model_name):
    cm = confusion_matrix(labels, preds)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(10, 10))
    display.plot(values_format="d", ax=ax, xticks_rotation=45)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.savefig(os.path.join(CM_DIR, f"{model_name}_confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()


def save_prediction_examples(model, test_dataset, model_name, num_examples=5):
    model.eval()

    correct_examples = []
    wrong_examples = []

    with torch.no_grad():
        for image, label in test_dataset:
            image_input = image.unsqueeze(0).to(device)

            logits = model(image_input)
            pred = torch.argmax(logits, dim=1).item()

            example = {
                "image": image,
                "true_label": label,
                "predicted_label": pred
            }

            if pred == label and len(correct_examples) < num_examples:
                correct_examples.append(example)

            if pred != label and len(wrong_examples) < num_examples:
                wrong_examples.append(example)

            if len(correct_examples) >= num_examples and len(wrong_examples) >= num_examples:
                break

    rows = []

    for ex in correct_examples:
        rows.append({
            "Model": model_name,
            "Status": "Benar",
            "True Label": class_names[ex["true_label"]],
            "Predicted Label": class_names[ex["predicted_label"]]
        })

    for ex in wrong_examples:
        rows.append({
            "Model": model_name,
            "Status": "Salah",
            "True Label": class_names[ex["true_label"]],
            "Predicted Label": class_names[ex["predicted_label"]]
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, f"prediction_examples_{model_name}.csv")
    df.to_csv(csv_path, index=False)

    examples = correct_examples + wrong_examples

    plt.figure(figsize=(12, 5))

    for i, ex in enumerate(examples):
        plt.subplot(2, num_examples, i + 1)
        image = ex["image"].squeeze().numpy()
        plt.imshow(image, cmap="gray")
        plt.axis("off")

        status = "Benar" if ex["true_label"] == ex["predicted_label"] else "Salah"
        title = f"{status}\nT:{class_names[ex['true_label']]}\nP:{class_names[ex['predicted_label']]}"
        plt.title(title, fontsize=8)

    plt.tight_layout()
    img_path = os.path.join(OUTPUT_DIR, f"prediction_examples_{model_name}.png")
    plt.savefig(img_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Contoh prediksi disimpan di: {csv_path}")
    print(f"Gambar contoh prediksi disimpan di: {img_path}")


def run_experiment(model_name, model, train_loader, test_loader, test_dataset, catatan):
    print("\n" + "=" * 70)
    print(f"Mulai eksperimen: {model_name}")
    print("=" * 70)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }

    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        test_loss, test_acc, labels, preds = evaluate(
            model,
            test_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Test  Loss: {test_loss:.4f} | Test  Acc: {test_acc:.4f}")

    end_time = time.time()
    running_time = end_time - start_time

    final_test_loss, final_test_acc, final_labels, final_preds = evaluate(
        model,
        test_loader,
        criterion
    )

    plot_history(history, model_name)
    save_confusion_matrix(final_labels, final_preds, model_name)
    save_prediction_examples(model, test_dataset, model_name)

    print("\nClassification Report:")
    print(classification_report(
        final_labels,
        final_preds,
        target_names=class_names
    ))

    model_path = os.path.join(MODEL_DIR, f"{model_name}.pt")
    torch.save(model.state_dict(), model_path)

    result = {
        "Model": model_name,
        "Dataset": "Fashion-MNIST",
        "Accuracy": final_test_acc,
        "Loss": final_test_loss,
        "Parameter": count_parameters(model),
        "Waktu_detik": running_time,
        "Catatan": catatan
    }

    return result


# ============================================================
# 7. MAIN PROGRAM
# ============================================================

def main():
    print("Load Fashion-MNIST dataset...")

    train_loader, test_loader, test_dataset = get_fashion_mnist_loaders()

    results = []

    # ========================================================
    # Eksperimen 1: ViT patch size 4
    # ========================================================

    vit_patch4 = VisionTransformer(
        img_size=IMG_SIZE,
        patch_size=4,
        in_channels=1,
        num_classes=NUM_CLASSES,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        ff_dim=256
    )

    results.append(run_experiment(
        model_name="ViT_patch4",
        model=vit_patch4,
        train_loader=train_loader,
        test_loader=test_loader,
        test_dataset=test_dataset,
        catatan="Model utama Vision Transformer, patch size 4"
    ))

    # ========================================================
    # Eksperimen 2: CNN pembanding
    # ========================================================

    cnn = SimpleCNN(num_classes=NUM_CLASSES)

    results.append(run_experiment(
        model_name="CNN_Vision",
        model=cnn,
        train_loader=train_loader,
        test_loader=test_loader,
        test_dataset=test_dataset,
        catatan="Model pembanding 1, CNN sederhana"
    ))

    # ========================================================
    # Eksperimen 3: MLP pembanding
    # ========================================================

    mlp = SimpleMLP(num_classes=NUM_CLASSES)

    results.append(run_experiment(
        model_name="MLP_Vision",
        model=mlp,
        train_loader=train_loader,
        test_loader=test_loader,
        test_dataset=test_dataset,
        catatan="Model pembanding 2, MLP sederhana"
    ))

    # ========================================================
    # Eksperimen 4: ViT patch size 7
    # ========================================================

    vit_patch7 = VisionTransformer(
        img_size=IMG_SIZE,
        patch_size=7,
        in_channels=1,
        num_classes=NUM_CLASSES,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        ff_dim=256
    )

    results.append(run_experiment(
        model_name="ViT_patch7",
        model=vit_patch7,
        train_loader=train_loader,
        test_loader=test_loader,
        test_dataset=test_dataset,
        catatan="Variasi patch size Vision Transformer, patch size 7"
    ))

    results_df = pd.DataFrame(results)
    results_path = os.path.join(OUTPUT_DIR, "results_vision.csv")
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 70)
    print("SEMUA EKSPERIMEN BAGIAN C SELESAI")
    print("=" * 70)

    print("\nTabel hasil:")
    print(results_df)

    print("\nFile hasil disimpan di:")
    print("-", results_path)
    print("-", PLOT_DIR)
    print("-", CM_DIR)
    print("-", MODEL_DIR)
    print("-", "outputs/prediction_examples_*.csv")
    print("-", "outputs/prediction_examples_*.png")


if __name__ == "__main__":
    main()