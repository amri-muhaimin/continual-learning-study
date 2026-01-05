import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ============================================================
#  Utilities: reproducibility
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
#  1. Dataset: CIFAR-10 FSCIL splits (base vs novel, few-shot)
# ============================================================

def get_cifar10_fscil_splits(
    root='./data',
    base_classes=[0, 1, 2, 3, 4],
    novel_classes=[5, 6, 7, 8, 9],
    k_shot=10,
    batch_size=64,
    seed=42
):
    """
    Return:
      - base_train_loader  : banyak data dari base_classes
      - base_test_loader   : test subset utk base_classes
      - novel_train_loader : K-shot per novel class
      - novel_test_loader  : test subset utk novel_classes
      - all_test_loader    : full test CIFAR-10 (0-9)
    """

    # CIFAR-10 mean & std (standard)
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = datasets.CIFAR10(root, train=True, download=True, transform=transform)
    test_dataset  = datasets.CIFAR10(root, train=False, download=True, transform=transform)

    base_classes = set(base_classes)
    novel_classes = set(novel_classes)

    # CIFAR-10 targets biasanya list, kita jadikan np.array
    train_targets = np.array(train_dataset.targets)
    test_targets  = np.array(test_dataset.targets)

    # --- Base train/test ---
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


# ============================================================
#  2. Model: CNN backbone untuk CIFAR-10
# ============================================================

class ConvEmbeddingNetCIFAR(nn.Module):
    def __init__(self, emb_dim=256, num_classes=10):
        super().__init__()
        # Input: [B, 3, 32, 32]
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),        # 16 x 16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),        # 8 x 8

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),  # 1 x 1
        )
        self.flatten = nn.Flatten()
        self.fc_emb = nn.Linear(256, emb_dim)   # 256 dari AdaptiveAvgPool
        self.fc_cls = nn.Linear(emb_dim, num_classes)

    def forward(self, x, return_embedding=False):
        h = self.features(x)       # [B, 256, 1, 1]
        h = self.flatten(h)        # [B, 256]
        emb = self.fc_emb(h)       # [B, emb_dim]
        if return_embedding:
            return emb
        logits = self.fc_cls(emb)  # [B, num_classes]
        return logits


# ============================================================
#  3. Base training: supervised di base classes
# ============================================================

def train_base_extractor(
    model, train_loader, test_loader,
    device, num_epochs=30, lr=1e-3
):
    """
    Melatih backbone ConvEmbeddingNetCIFAR di base classes dengan CrossEntropy.
    """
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
            logits = model(x)  # pakai head klasifikasi
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # Eval di base test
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


# ============================================================
#  4. Prototypes: mean embedding per class
# ============================================================

def compute_prototypes(model, data_loader, device):
    """
    Hitung prototipe (mean embedding) per kelas dari data_loader.
    Return dict: {class_label (int) -> prototype tensor [emb_dim]}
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


# ============================================================
#  5. Evaluasi dengan nearest prototype
# ============================================================

def evaluate_with_prototypes(model, prototypes, data_loader, device, restrict_classes=None):
    """
    Evaluasi classifier prototipe:
      - model: backbone → embedding
      - prototypes: dict {class_label -> prototype [D]}
      - restrict_classes: subset kelas yang dievaluasi (atau None utk semua)
    """
    model.eval()
    correct, total = 0, 0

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
                if mask.sum().item() == 0:
                    continue
                x = x[mask]
                y = y[mask]

            emb = model(x, return_embedding=True)  # [B, D]

            emb_expanded = emb.unsqueeze(1)       # [B, 1, D]
            protos_expanded = protos.unsqueeze(0) # [1, C, D]
            dists = torch.sum((emb_expanded - protos_expanded) ** 2, dim=2)  # [B, C]

            pred_idx = torch.argmin(dists, dim=1)   # [B]
            preds = labels_tensor[pred_idx]         # [B]

            correct += (preds == y).sum().item()
            total += y.size(0)

    return correct / total if total > 0 else 0.0


# ============================================================
#  6. Main FSCIL pipeline untuk CIFAR-10
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_classes', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--novel_classes', type=int, nargs='+', default=[5, 6, 7, 8, 9])
    parser.add_argument('--k_shot', type=int, default=10)
    parser.add_argument('--emb_dim', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print("=== Loading CIFAR-10 splits for FSCIL ===")
    (
        base_train_loader,
        base_test_loader,
        novel_train_loader,
        novel_test_loader,
        all_test_loader
    ) = get_cifar10_fscil_splits(
        base_classes=args.base_classes,
        novel_classes=args.novel_classes,
        k_shot=args.k_shot,
        batch_size=args.batch_size,
        seed=args.seed
    )

    print("=== Initializing ConvEmbeddingNetCIFAR ===")
    model = ConvEmbeddingNetCIFAR(emb_dim=args.emb_dim, num_classes=10)

    print("=== Training feature extractor on base classes (CIFAR-10) ===")
    train_base_extractor(
        model, base_train_loader, base_test_loader,
        device=device,
        num_epochs=args.epochs,
        lr=args.lr
    )

    print("=== Computing base prototypes (CIFAR-10) ===")
    base_prototypes = compute_prototypes(model, base_train_loader, device=device)
    print(f"Base prototypes for classes: {sorted(base_prototypes.keys())}")

    base_acc_before = evaluate_with_prototypes(
        model, base_prototypes, base_test_loader, device=device,
        restrict_classes=set(args.base_classes)
    )
    print(f"Base-only accuracy (before adding novel classes): {base_acc_before:.4f}")

    print("=== Computing novel prototypes from few-shot data (CIFAR-10) ===")
    novel_prototypes = compute_prototypes(model, novel_train_loader, device=device)
    print(f"Novel prototypes for classes: {sorted(novel_prototypes.keys())}")

    all_prototypes = {}
    all_prototypes.update(base_prototypes)
    all_prototypes.update(novel_prototypes)

    print("=== Evaluating after adding novel classes (FSCIL CIFAR-10) ===")
    base_acc_after = evaluate_with_prototypes(
        model, all_prototypes, base_test_loader, device=device,
        restrict_classes=set(args.base_classes)
    )
    print(f"Base classes accuracy (after adding novel): {base_acc_after:.4f}")

    novel_acc = evaluate_with_prototypes(
        model, all_prototypes, novel_test_loader, device=device,
        restrict_classes=set(args.novel_classes)
    )
    print(f"Novel classes accuracy (few-shot): {novel_acc:.4f}")

    all_acc = evaluate_with_prototypes(
        model, all_prototypes, all_test_loader, device=device,
        restrict_classes=None
    )
    print(f"Overall accuracy on all test classes (0-9): {all_acc:.4f}")

if __name__ == '__main__':
    main()
