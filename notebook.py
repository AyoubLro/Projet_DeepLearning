"""
Projet de fin de module Deep Learning - EMSI Casablanca
Auteur :
     Ayoub Louraoui
Execution :
    python projet_deep_learning_complet.py

Dependances : torch, torchvision, numpy, scikit-learn, matplotlib, pandas
"""

import os
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

RESULTS_DIR = Path("resultats_projet")
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR = Path("modeles_sauvegardes")
MODELS_DIR.mkdir(exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device utilise :", DEVICE)


def save_confusion_matrix(cm, title, filename):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Vraie classe")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=150)
    plt.close(fig)


def save_training_curve(history, title, filename):
    if not history:
        return
    epochs = range(1, len(history) + 1)
    losses = [h["loss"] for h in history]
    accs = [h["accuracy"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, losses, marker="o", label="Loss")
    ax.plot(epochs, accs, marker="o", label="Accuracy")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=150)
    plt.close(fig)


def evaluate_classification(model, dataloader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            logits = model(X)
            pred = logits.argmax(dim=1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def train_classification_model(model, train_loader, test_loader, epochs=5, lr=1e-3, clip_grad=False):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            if clip_grad:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        metrics = evaluate_classification(model, test_loader)
        row = {"epoch": epoch, "loss": total_loss / max(1, len(train_loader)), **{k: v for k, v in metrics.items() if k != "confusion_matrix"}}
        history.append(row)
        print(f"Epoch {epoch}/{epochs} | loss={row['loss']:.4f} | acc={row['accuracy']:.4f} | f1={row['f1']:.4f}")
    return history


def init_gaussian(module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0, std=0.01)
        nn.init.zeros_(module.bias)


def init_constant(module):
    if isinstance(module, nn.Linear):
        nn.init.constant_(module.weight, 1.0)
        nn.init.zeros_(module.bias)


def init_xavier(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class MLPSequential(nn.Module):
    def __init__(self, input_dim=30, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, num_classes)
        )
    def forward(self, x):
        return self.net(x)


class MLPCustom(nn.Module):
    def __init__(self, input_dim=30, num_classes=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def partie_mlp():
    print("\n================ PARTIE I : MLP / PyTorch ================")
    data = load_breast_cancer()
    X = StandardScaler().fit_transform(data.data)
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    model_seq = MLPSequential()
    print("\nParametres model Sequential :")
    for name, param in model_seq.named_parameters():
        print(name, param.shape)

    results = []
    for init_name, init_func in [("gaussienne", init_gaussian), ("constante", init_constant), ("xavier", init_xavier)]:
        print(f"\n--- Initialisation {init_name} ---")
        model = MLPCustom()
        model.apply(init_func)
        history = train_classification_model(model, train_loader, test_loader, epochs=5, lr=1e-3)
        metrics = evaluate_classification(model, test_loader)
        results.append({"partie": "MLP", "modele": f"MLP_{init_name}", **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
        save_training_curve(history, f"MLP - init {init_name}", f"courbe_mlp_{init_name}.png")
        if init_name == "xavier":
            torch.save(model.state_dict(), MODELS_DIR / "best_mlp_model.pth")
            save_confusion_matrix(metrics["confusion_matrix"], "Matrice de confusion - MLP Xavier", "cm_mlp_xavier.png")
            loaded = MLPCustom().to(DEVICE)
            loaded.load_state_dict(torch.load(MODELS_DIR / "best_mlp_model.pth", map_location=DEVICE))
            loaded.eval()
            print("Modele MLP sauvegarde et recharge avec succes.")
    return results


def corr2d(X, K):
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i+h, j:j+w] * K).sum()
    return Y


def pool2d(X, pool_size, mode="max"):
    p_h, p_w = pool_size
    Y = torch.zeros((X.shape[0] - p_h + 1, X.shape[1] - p_w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            region = X[i:i+p_h, j:j+p_w]
            Y[i, j] = region.max() if mode == "max" else region.mean()
    return Y


class MLPImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(28*28, 256), nn.ReLU(), nn.Linear(256, 10))
    def forward(self, x):
        return self.net(x)


class CNNLeNet(nn.Module):
    def __init__(self, pooling_type="max", use_conv1x1=False, stride_first=1):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2, stride=stride_first)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.use_conv1x1 = use_conv1x1
        self.conv1x1 = nn.Conv2d(16, 16, kernel_size=1) if use_conv1x1 else None
        self.pool = nn.MaxPool2d(2, 2) if pooling_type == "max" else nn.AvgPool2d(2, 2)
        # calcul dynamique de la taille flatten
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)
            out = self._features(dummy)
            flatten_dim = out.flatten(1).shape[1]
        self.fc = nn.Sequential(nn.Linear(flatten_dim, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))
    def _features(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        if self.conv1x1 is not None:
            x = torch.relu(self.conv1x1(x))
        return x
    def forward(self, x):
        x = self._features(x)
        return self.fc(torch.flatten(x, 1))


def partie_cnn():
    print("\n================ PARTIE II : CNN / Images ================")
    X_ex = torch.tensor([[0., 1., 2.], [3., 4., 5.], [6., 7., 8.]])
    K_ex = torch.tensor([[0., 1.], [2., 3.]])
    print("Correlation croisee exemple :\n", corr2d(X_ex, K_ex))
    print("Max-pooling exemple :\n", pool2d(X_ex, (2, 2), "max"))
    print("Average-pooling exemple :\n", pool2d(X_ex, (2, 2), "avg"))

    transform = transforms.ToTensor()
    train_set = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    # sous-echantillon pour execution plus rapide; enlever ces lignes pour entrainement complet
    train_set, _ = random_split(train_set, [12000, len(train_set)-12000], generator=torch.Generator().manual_seed(SEED))
    test_set, _ = random_split(test_set, [2000, len(test_set)-2000], generator=torch.Generator().manual_seed(SEED))
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=128)

    experiments = [("MLP_image", MLPImage()), ("CNN_max", CNNLeNet("max", False)), ("CNN_avg_conv1x1", CNNLeNet("avg", True)), ("CNN_stride2", CNNLeNet("max", False, stride_first=2))]
    results = []
    best_model = None
    best_acc = -1
    for name, model in experiments:
        print(f"\n--- Entrainement {name} ---")
        hist = train_classification_model(model, train_loader, test_loader, epochs=3, lr=1e-3)
        metrics = evaluate_classification(model, test_loader)
        results.append({"partie": "CNN", "modele": name, **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
        save_training_curve(hist, name, f"courbe_{name}.png")
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_model = model
            save_confusion_matrix(metrics["confusion_matrix"], f"Matrice de confusion - {name}", "cm_cnn_best.png")
    torch.save(best_model.state_dict(), MODELS_DIR / "best_cnn_model.pth")
    # cartes de caracteristiques
    best_model.eval()
    img, label = test_set[0]
    with torch.no_grad():
        fmap = torch.relu(best_model.conv1(img.unsqueeze(0).to(DEVICE))).cpu()[0]
    fig, axes = plt.subplots(1, min(6, fmap.shape[0]), figsize=(10, 2))
    for i, ax in enumerate(np.ravel(axes)):
        ax.imshow(fmap[i])
        ax.axis("off")
        ax.set_title(f"Carte {i+1}")
    fig.suptitle(f"Cartes de caracteristiques apres conv1 - label {label}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "cartes_caracteristiques_cnn.png", dpi=150)
    plt.close(fig)
    return results


class RNNClassifier(nn.Module):
    def __init__(self, model_type="RNN", input_size=1, hidden_size=64):
        super().__init__()
        self.model_type = model_type
        if model_type == "RNN":
            self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        elif model_type == "LSTM":
            self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        elif model_type == "GRU":
            self.rnn = nn.GRU(input_size, hidden_size, batch_first=True)
        else:
            raise ValueError("model_type doit etre RNN, LSTM ou GRU")
        self.fc = nn.Linear(hidden_size, 2)
    def forward(self, x):
        if self.model_type == "LSTM":
            output, (hn, cn) = self.rnn(x)
        else:
            output, hn = self.rnn(x)
        return self.fc(output[:, -1, :])


def generate_sequence_dataset(n_samples=2500, seq_len=20):
    X = np.random.rand(n_samples, seq_len, 1).astype(np.float32)
    y = (X.sum(axis=1) > (seq_len / 2)).astype(np.int64).reshape(-1)
    return torch.tensor(X), torch.tensor(y)


def partie_rnn():
    print("\n================ PARTIE III : RNN / LSTM / GRU ================")
    X, y = generate_sequence_dataset()
    ds = TensorDataset(X, y)
    train_ds, test_ds = random_split(ds, [2000, 500], generator=torch.Generator().manual_seed(SEED))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)
    results = []
    for model_type in ["RNN", "LSTM", "GRU"]:
        print(f"\n--- Entrainement {model_type} avec gradient clipping ---")
        model = RNNClassifier(model_type)
        start = time.time()
        hist = train_classification_model(model, train_loader, test_loader, epochs=5, lr=1e-3, clip_grad=True)
        elapsed = time.time() - start
        metrics = evaluate_classification(model, test_loader)
        results.append({"partie": "RNN", "modele": model_type, "temps_sec": elapsed, **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
        save_training_curve(hist, model_type, f"courbe_{model_type}.png")
        if model_type == "GRU":
            torch.save(model.state_dict(), MODELS_DIR / "best_gru_model.pth")
            save_confusion_matrix(metrics["confusion_matrix"], "Matrice de confusion - GRU", "cm_gru.png")
    return results


class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size=16, hidden_size=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
    def forward(self, x):
        x = self.embedding(x)
        outputs, hidden = self.gru(x)
        return outputs, hidden


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size=16, hidden_size=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    def forward(self, x, hidden):
        x = self.embedding(x)
        output, hidden = self.gru(x, hidden)
        return self.fc(output), hidden


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, embed_size=16, hidden_size=32):
        super().__init__()
        self.encoder = Encoder(vocab_size, embed_size, hidden_size)
        self.decoder = Decoder(vocab_size, embed_size, hidden_size)
    def forward(self, src, tgt):
        batch_size, tgt_len = tgt.shape
        vocab_size = self.decoder.fc.out_features
        outputs = torch.zeros(batch_size, tgt_len, vocab_size, device=DEVICE)
        _, hidden = self.encoder(src)
        dec_input = tgt[:, 0:1]
        for t in range(1, tgt_len):
            out, hidden = self.decoder(dec_input, hidden)
            outputs[:, t:t+1, :] = out
            dec_input = tgt[:, t:t+1]  # teacher forcing
        return outputs


def generate_seq2seq_data(n_samples=1000, seq_len=6, vocab_size=12):
    X = np.random.randint(2, vocab_size, size=(n_samples, seq_len))
    Y = np.flip(X, axis=1).copy()
    BOS = np.ones((n_samples, 1), dtype=np.int64)
    Y = np.concatenate([BOS, Y], axis=1)
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def greedy_decode(model, src, max_len=7):
    model.eval()
    src = src.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        _, hidden = model.encoder(src)
        dec_input = torch.tensor([[1]], dtype=torch.long, device=DEVICE)
        outputs = []
        for _ in range(max_len - 1):
            out, hidden = model.decoder(dec_input, hidden)
            pred = out.argmax(dim=-1)
            outputs.append(pred.item())
            dec_input = pred
    return outputs


def partie_seq2seq():
    print("\n================ MINI SEQ2SEQ : inversion de sequence ================")
    vocab_size = 12
    X, Y = generate_seq2seq_data(vocab_size=vocab_size)
    ds = TensorDataset(X, Y)
    train_ds, test_ds = random_split(ds, [800, 200], generator=torch.Generator().manual_seed(SEED))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    model = Seq2Seq(vocab_size).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(1, 6):
        model.train()
        total_loss = 0.0
        for src, tgt in train_loader:
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(src, tgt)
            loss = criterion(outputs[:, 1:, :].reshape(-1, vocab_size), tgt[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        avg = total_loss / len(train_loader)
        losses.append(avg)
        print(f"Seq2Seq Epoch {epoch}/5 | loss={avg:.4f}")
    torch.save(model.state_dict(), MODELS_DIR / "best_seq2seq_model.pth")
    sample_src, sample_tgt = X[0], Y[0]
    pred = greedy_decode(model, sample_src)
    print("Source :", sample_src.tolist())
    print("Cible attendue :", sample_tgt.tolist())
    print("Prediction greedy :", pred)
    pd.DataFrame({"epoch": list(range(1, 6)), "loss_seq2seq": losses}).to_csv(RESULTS_DIR / "loss_seq2seq.csv", index=False)
    return [{"partie": "Seq2Seq", "modele": "GRU_EncoderDecoder", "loss_finale": losses[-1]}]


def main():
    all_results = []
    all_results += partie_mlp()
    all_results += partie_cnn()
    all_results += partie_rnn()
    all_results += partie_seq2seq()
    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_DIR / "tableau_comparatif_resultats.csv", index=False)
    print("\nTous les resultats sont enregistres dans :", RESULTS_DIR.resolve())
    print("Tous les modeles sont enregistres dans :", MODELS_DIR.resolve())


if __name__ == "__main__":
    main()
