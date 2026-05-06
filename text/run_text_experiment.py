import os
import re
import time
import random
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from tqdm import tqdm


# ============================================================
# 1. KONFIGURASI
# ============================================================

SEED = 42

TRAIN_SIZE = 5000
TEST_SIZE = 1000

BATCH_SIZE = 64
NUM_EPOCHS = 5

VOCAB_SIZE = 30000
EMBED_DIM = 128
NUM_CLASSES = 2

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


# ============================================================
# 2. TOKENISASI DAN VOCABULARY
# ============================================================

def simple_tokenizer(text):
    text = text.lower()
    tokens = re.findall(r"\b\w+\b", text)
    return tokens


def build_vocab(texts, max_vocab_size=30000, min_freq=2):
    counter = Counter()

    for text in texts:
        counter.update(simple_tokenizer(text))

    vocab = {
        "<pad>": 0,
        "<unk>": 1
    }

    for word, freq in counter.most_common(max_vocab_size - 2):
        if freq >= min_freq:
            vocab[word] = len(vocab)

    return vocab


def encode_text(text, vocab, max_len):
    tokens = simple_tokenizer(text)
    ids = [vocab.get(token, vocab["<unk>"]) for token in tokens]

    if len(ids) > max_len:
        ids = ids[:max_len]

    attention_mask = [1] * len(ids)

    while len(ids) < max_len:
        ids.append(vocab["<pad>"])
        attention_mask.append(0)

    return torch.tensor(ids, dtype=torch.long), torch.tensor(attention_mask, dtype=torch.long)


# ============================================================
# 3. DATASET CLASS
# ============================================================

class IMDbDataset(Dataset):
    def __init__(self, hf_dataset, vocab, max_len):
        self.texts = hf_dataset["text"]
        self.labels = hf_dataset["label"]
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        input_ids, attention_mask = encode_text(
            self.texts[idx],
            self.vocab,
            self.max_len
        )

        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return input_ids, attention_mask, label


# ============================================================
# 4. MODEL TRANSFORMER TEXT CLASSIFICATION
# ============================================================

class TextTransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        num_classes,
        max_len,
        num_heads=4,
        num_layers=2,
        ff_dim=256,
        dropout=0.2,
        pad_idx=0
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx
        )

        self.pos_embedding = nn.Embedding(max_len, embed_dim)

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

    def forward(self, input_ids, attention_mask):
        batch_size, seq_len = input_ids.shape

        positions = torch.arange(seq_len, device=input_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, seq_len)

        x = self.embedding(input_ids) + self.pos_embedding(positions)

        key_padding_mask = attention_mask == 0

        x = self.transformer_encoder(
            x,
            src_key_padding_mask=key_padding_mask
        )

        mask = attention_mask.unsqueeze(-1).float()
        x = x * mask

        pooled = x.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        logits = self.classifier(self.dropout(pooled))

        return logits


# ============================================================
# 5. MODEL PEMBANDING 1: LSTM
# ============================================================

class LSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        num_classes,
        pad_idx=0,
        dropout=0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids, attention_mask):
        x = self.embedding(input_ids)

        outputs, (hidden, cell) = self.lstm(x)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        pooled = torch.cat((forward_hidden, backward_hidden), dim=1)

        logits = self.classifier(self.dropout(pooled))

        return logits


# ============================================================
# 6. MODEL PEMBANDING 2: CNN 1D
# ============================================================

class CNN1DClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        num_classes,
        pad_idx=0,
        num_filters=128,
        kernel_sizes=(3, 5, 7),
        dropout=0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx
        )

        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embed_dim,
                out_channels=num_filters,
                kernel_size=k
            )
            for k in kernel_sizes
        ])

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(
            num_filters * len(kernel_sizes),
            num_classes
        )

    def forward(self, input_ids, attention_mask):
        x = self.embedding(input_ids)
        x = x.permute(0, 2, 1)

        conv_outputs = []

        for conv in self.convs:
            conv_x = torch.relu(conv(x))
            pooled = torch.max(conv_x, dim=2).values
            conv_outputs.append(pooled)

        x = torch.cat(conv_outputs, dim=1)

        logits = self.classifier(self.dropout(x))

        return logits


# ============================================================
# 7. UTILITAS TRAINING DAN EVALUASI
# ============================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, dataloader, criterion, optimizer):
    model.train()

    total_loss = 0
    all_preds = []
    all_labels = []

    for input_ids, attention_mask, labels in tqdm(dataloader, desc="Training", leave=False):
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(input_ids, attention_mask)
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
        for input_ids, attention_mask, labels in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            logits = model(input_ids, attention_mask)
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
        display_labels=["Negative", "Positive"]
    )

    display.plot(values_format="d")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.savefig(os.path.join(CM_DIR, f"{model_name}_confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()


def save_prediction_examples(model, dataset_raw, vocab, max_len, model_name, num_examples=5):
    model.eval()

    correct_examples = []
    wrong_examples = []

    label_names = {
        0: "Negative",
        1: "Positive"
    }

    with torch.no_grad():
        for item in dataset_raw:
            text = item["text"]
            true_label = item["label"]

            input_ids, attention_mask = encode_text(text, vocab, max_len)

            input_ids = input_ids.unsqueeze(0).to(device)
            attention_mask = attention_mask.unsqueeze(0).to(device)

            logits = model(input_ids, attention_mask)
            pred_label = torch.argmax(logits, dim=1).item()

            example = {
                "text": text[:500],
                "true_label": label_names[true_label],
                "predicted_label": label_names[pred_label]
            }

            if pred_label == true_label and len(correct_examples) < num_examples:
                correct_examples.append(example)

            if pred_label != true_label and len(wrong_examples) < num_examples:
                wrong_examples.append(example)

            if len(correct_examples) >= num_examples and len(wrong_examples) >= num_examples:
                break

    examples = []

    for ex in correct_examples:
        examples.append({
            "Model": model_name,
            "Status": "Benar",
            "True Label": ex["true_label"],
            "Predicted Label": ex["predicted_label"],
            "Review Text": ex["text"]
        })

    for ex in wrong_examples:
        examples.append({
            "Model": model_name,
            "Status": "Salah",
            "True Label": ex["true_label"],
            "Predicted Label": ex["predicted_label"],
            "Review Text": ex["text"]
        })

    examples_df = pd.DataFrame(examples)

    output_path = os.path.join(
        OUTPUT_DIR,
        f"prediction_examples_{model_name}.csv"
    )

    examples_df.to_csv(output_path, index=False)

    print(f"Contoh prediksi benar/salah disimpan di: {output_path}")


def run_experiment(model_name, model, train_loader, test_loader, test_raw, vocab, max_len, catatan):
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
    save_prediction_examples(model, test_raw, vocab, max_len, model_name)

    print("\nClassification Report:")
    print(classification_report(
        final_labels,
        final_preds,
        target_names=["Negative", "Positive"]
    ))

    model_path = os.path.join(MODEL_DIR, f"{model_name}.pt")
    torch.save(model.state_dict(), model_path)

    result = {
        "Model": model_name,
        "Dataset": "IMDb Review Dataset",
        "Accuracy": final_test_acc,
        "Loss": final_test_loss,
        "Parameter": count_parameters(model),
        "Waktu_detik": running_time,
        "Catatan": catatan
    }

    return result


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():
    print("Load IMDb dataset...")

    dataset = load_dataset("imdb")

    train_raw = dataset["train"].shuffle(seed=SEED).select(range(TRAIN_SIZE))
    test_raw = dataset["test"].shuffle(seed=SEED).select(range(TEST_SIZE))

    print("Jumlah data train:", len(train_raw))
    print("Jumlah data test :", len(test_raw))

    print("Membangun vocabulary...")
    vocab = build_vocab(train_raw["text"], max_vocab_size=VOCAB_SIZE)

    print("Ukuran vocabulary:", len(vocab))

    results = []

    # ========================================================
    # DataLoader max_len 128
    # ========================================================

    max_len_128 = 128

    train_dataset_128 = IMDbDataset(train_raw, vocab, max_len=max_len_128)
    test_dataset_128 = IMDbDataset(test_raw, vocab, max_len=max_len_128)

    train_loader_128 = DataLoader(
        train_dataset_128,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader_128 = DataLoader(
        test_dataset_128,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # ========================================================
    # Eksperimen 1: Transformer max_len 128
    # ========================================================

    transformer_128 = TextTransformerClassifier(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        num_classes=NUM_CLASSES,
        max_len=max_len_128,
        num_heads=4,
        num_layers=2,
        ff_dim=256
    )

    results.append(run_experiment(
        model_name="Transformer_Text_maxlen128",
        model=transformer_128,
        train_loader=train_loader_128,
        test_loader=test_loader_128,
        test_raw=test_raw,
        vocab=vocab,
        max_len=max_len_128,
        catatan="Model utama Transformer, sequence length 128"
    ))

    # ========================================================
    # Eksperimen 2: LSTM max_len 128
    # ========================================================

    lstm = LSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=128,
        num_classes=NUM_CLASSES
    )

    results.append(run_experiment(
        model_name="LSTM_Text_maxlen128",
        model=lstm,
        train_loader=train_loader_128,
        test_loader=test_loader_128,
        test_raw=test_raw,
        vocab=vocab,
        max_len=max_len_128,
        catatan="Model pembanding 1, LSTM, sequence length 128"
    ))

    # ========================================================
    # Eksperimen 3: CNN 1D max_len 128
    # ========================================================

    cnn1d = CNN1DClassifier(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        num_classes=NUM_CLASSES
    )

    results.append(run_experiment(
        model_name="CNN1D_Text_maxlen128",
        model=cnn1d,
        train_loader=train_loader_128,
        test_loader=test_loader_128,
        test_raw=test_raw,
        vocab=vocab,
        max_len=max_len_128,
        catatan="Model pembanding 2, CNN 1D, sequence length 128"
    ))

    # ========================================================
    # DataLoader max_len 64
    # ========================================================

    max_len_64 = 64

    train_dataset_64 = IMDbDataset(train_raw, vocab, max_len=max_len_64)
    test_dataset_64 = IMDbDataset(test_raw, vocab, max_len=max_len_64)

    train_loader_64 = DataLoader(
        train_dataset_64,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader_64 = DataLoader(
        test_dataset_64,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # ========================================================
    # Eksperimen 4: Transformer max_len 64
    # ========================================================

    transformer_64 = TextTransformerClassifier(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        num_classes=NUM_CLASSES,
        max_len=max_len_64,
        num_heads=4,
        num_layers=2,
        ff_dim=256
    )

    results.append(run_experiment(
        model_name="Transformer_Text_maxlen64",
        model=transformer_64,
        train_loader=train_loader_64,
        test_loader=test_loader_64,
        test_raw=test_raw,
        vocab=vocab,
        max_len=max_len_64,
        catatan="Variasi sequence length Transformer, max_len 64"
    ))

    # ========================================================
    # Simpan tabel hasil
    # ========================================================

    results_df = pd.DataFrame(results)
    results_path = os.path.join(OUTPUT_DIR, "results_text.csv")
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 70)
    print("SEMUA EKSPERIMEN BAGIAN B SELESAI")
    print("=" * 70)

    print("\nTabel hasil:")
    print(results_df)

    print("\nFile hasil disimpan di:")
    print("-", results_path)
    print("-", PLOT_DIR)
    print("-", CM_DIR)
    print("-", MODEL_DIR)
    print("-", "outputs/prediction_examples_*.csv")


if __name__ == "__main__":
    main()
