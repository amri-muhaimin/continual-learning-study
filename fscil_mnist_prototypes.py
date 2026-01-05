import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


#--- Split MNIST untuk FSCIL (Base Novel + Few Shot) ---#

def get_mnist_fscil_splits(
    root='./data',
    base_classes=[0, 1, 2, 3, 4],
    novel_classes=[5, 6, 7, 8, 9],
    k_shot=10,
    batch_size=64,
    seed=42
):
    """
    Return:
      - base_train_loader  : banyak data base classes
      - base_test_loader   : test utk base classes
      - novel_train_loader : K-shot per novel class
      - novel_test_loader  : test utk novel classes
      - all_test_loader    : test utk semua classes 0-9
    """
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(root, train=True, download=True, transform=transform)
    test_dataset  = datasets.MNIST(root, train=False, download=True, transform=transform)

    base_classes = set(base_classes)
    novel_classes = set(novel_classes)

    # --- Base train/test ---
    train_targets = np.array(train_dataset.targets)
    test_targets  = np.array(test_dataset.targets)

    base_train_indices = np.where(np.isin(train_targets, list(base_classes)))[0]
    base_test_indices  = np.where(np.isin(test_targets, list(base_classes)))[0]

    base_train_subset = Subset(train_dataset, base_train_indices.tolist())
    base_test_subset  = Subset(test_dataset, base_test_indices.tolist())

    base_train_loader = DataLoader(base_train_subset, batch_size=batch_size, shuffle=True)
    base_test_loader  = DataLoader(base_test_subset, batch_size=batch_size, shuffle=False)

    # --- Few-shot novel train ---
    rng = np.random.default_rng(seed)
    novel_train_indices = []

    for c in novel_classes:
        idx_c = np.where(train_targets == c)[0]
        if len(idx_c) < k_shot:
            raise ValueError(f"Class {c} has only {len(idx_c)} samples, need at least {k_shot}")
        chosen = rng.choice(idx_c, size=k_shot, replace=False)
        novel_train_indices.extend(chosen.tolist())

    novel_train_subset = Subset(train_dataset, novel_train_indices)
    novel_train_loader = DataLoader(novel_train_subset, batch_size=batch_size, shuffle=False)

    # --- Novel test subset ---
    novel_test_indices = np.where(np.isin(test_targets, list(novel_classes)))[0]
    novel_test_subset  = Subset(test_dataset, novel_test_indices.tolist())
    novel_test_loader  = DataLoader(novel_test_subset, batch_size=batch_size, shuffle=False)

    # --- All test (0-9) ---
    all_test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return (
        base_train_loader,
        base_test_loader,
        novel_train_loader,
        novel_test_loader,
        all_test_loader
    )

#--- CNN feature extractor (dengan classifier untuk base training) ---#

class ConvEmbeddingNet(nn.Module):
    def __init__(self, emb_dim=128, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
        )
        self.flatten = nn.Flatten()
        self.fc_emb = nn.Linear(64 * 7 * 7, emb_dim)
        self.fc_cls = nn.Linear(emb_dim, num_classes)

    def forward(self, x, return_embedding=False):
        h = self.features(x)
        h = self.flatten(h)
        emb = self.fc_emb(h)
        if return_embedding:
            return emb
        logits = self.fc_cls(emb)
        return logits


# --- Train feature extractor on base classes --- #
def train_base_extractor(
    model, train_loader, test_loader,
    device, num_epochs=10, lr=1e-3
):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        total, correct = 0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        train_loss = running_loss / total
        train_acc  = correct / total

        # eval di base test
        model.eval()
        correct_test, total_test = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                preds = logits.argmax(dim=1)
                correct_test += (preds == y).sum().item()
                total_test += y.size(0)
        test_acc = correct_test / total_test

        print(f"[Base Train] Epoch {epoch}/{num_epochs} "
              f"Train Loss: {train_loss:.4f} "
              f"Train Acc: {train_acc:.4f} "
              f"Base Test Acc: {test_acc:.4f}")

# --- Fungsi untuk menghitung prototype class --- #
def compute_prototypes(model, data_loader, device):
    """
    Menghitung prototipe (mean embedding) per kelas dari suatu data_loader.
    Return: dict {class_label (int) -> prototype tensor [emb_dim]}
    """
    model.eval()
    prototypes = {}
    counts = {}

    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            emb = model(x, return_embedding=True)  # [B, D]
            for e, label in zip(emb, y):
                c = int(label.item())
                if c not in prototypes:
                    prototypes[c] = e.detach().clone()
                    counts[c] = 1
                else:
                    prototypes[c] += e.detach()
                    counts[c] += 1

    for c in prototypes:
        prototypes[c] /= counts[c]

    return prototypes


# --- klasifikasi dengan prototiepe --- #
def evaluate_with_prototypes(model, prototypes, data_loader, device, restrict_classes=None):
    """
    Evaluasi classifier berbasis prototipe.
    - prototypes: dict {class_label -> prototype tensor [D]}
    - restrict_classes: jika tidak None, hanya hitung akurasi utk kelas-kelas ini.
    """
    model.eval()
    correct, total = 0, 0

    # siapkan tensor prototipe
    labels = sorted(prototypes.keys())
    proto_list = [prototypes[c].to(device) for c in labels]
    protos = torch.stack(proto_list, dim=0)  # [C, D]
    labels_tensor = torch.tensor(labels, device=device, dtype=torch.long)

    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)

            if restrict_classes is not None:
                mask = torch.zeros_like(y, dtype=torch.bool)
                for c in restrict_classes:
                    mask = mask | (y == c)
                # kalau tidak ada sample kelas yang diinginkan di batch ini, skip
                if mask.sum().item() == 0:
                    continue
                x = x[mask]
                y = y[mask]

            emb = model(x, return_embedding=True)  # [B, D]

            # hitung jarak kuadrat ke semua prototipe: dists [B, C]
            emb_expanded = emb.unsqueeze(1)        # [B, 1, D]
            protos_expanded = protos.unsqueeze(0)  # [1, C, D]
            dists = torch.sum((emb_expanded - protos_expanded) ** 2, dim=2)

            pred_idx = torch.argmin(dists, dim=1)     # [B]
            preds = labels_tensor[pred_idx]           # [B]

            correct += (preds == y).sum().item()
            total += y.size(0)

    return correct / total if total > 0 else 0.0


# --- Main pipeline --- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_classes', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--novel_classes', type=int, nargs='+', default=[5, 6, 7, 8, 9])
    parser.add_argument('--k_shot', type=int, default=10)
    parser.add_argument('--emb_dim', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print("=== Loading MNIST splits for FSCIL ===")
    base_train_loader, base_test_loader, novel_train_loader, novel_test_loader, all_test_loader = \
        get_mnist_fscil_splits(
            base_classes=args.base_classes,
            novel_classes=args.novel_classes,
            k_shot=args.k_shot,
            batch_size=args.batch_size,
            seed=args.seed
        )

    # 1) Inisialisasi model
    print("=== Initializing ConvEmbeddingNet ===")
    model = ConvEmbeddingNet(emb_dim=args.emb_dim, num_classes=10)

    # 2) Base training di base classes
    print("=== Training feature extractor on base classes ===")
    train_base_extractor(
        model, base_train_loader, base_test_loader,
        device=device,
        num_epochs=args.epochs,
        lr=args.lr
    )

    # 3) Hitung prototipe base classes
    print("=== Computing base prototypes ===")
    base_prototypes = compute_prototypes(model, base_train_loader, device=device)
    print(f"Base prototypes for classes: {sorted(base_prototypes.keys())}")

    # Evaluasi prototipe base di base test
    base_acc_before = evaluate_with_prototypes(
        model, base_prototypes, base_test_loader, device=device,
        restrict_classes=set(args.base_classes)
    )
    print(f"Base-only accuracy (before adding novel classes): {base_acc_before:.4f}")

    # 4) Increment: few-shot novel classes → hitung prototipe novel
    print("=== Computing novel prototypes from few-shot data ===")
    novel_prototypes = compute_prototypes(model, novel_train_loader, device=device)
    print(f"Novel prototypes for classes: {sorted(novel_prototypes.keys())}")

    # Gabungkan semua prototipe
    all_prototypes = {}
    all_prototypes.update(base_prototypes)
    all_prototypes.update(novel_prototypes)

    # 5) Evaluasi setelah incremental step
    print("=== Evaluating after adding novel classes ===")

    # 5a) Akurasi di base classes (cek apakah terganggu oleh novel)
    base_acc_after = evaluate_with_prototypes(
        model, all_prototypes, base_test_loader, device=device,
        restrict_classes=set(args.base_classes)
    )
    print(f"Base classes accuracy (after adding novel): {base_acc_after:.4f}")

    # 5b) Akurasi di novel classes saja
    novel_acc = evaluate_with_prototypes(
        model, all_prototypes, novel_test_loader, device=device,
        restrict_classes=set(args.novel_classes)
    )
    print(f"Novel classes accuracy (few-shot): {novel_acc:.4f}")

    # 5c) Akurasi di semua kelas 0-9
    all_acc = evaluate_with_prototypes(
        model, all_prototypes, all_test_loader, device=device,
        restrict_classes=None  # evaluasi di semua label yang muncul
    )
    print(f"Overall accuracy on all test classes (0-9): {all_acc:.4f}")

if __name__ == '__main__':
    main()

