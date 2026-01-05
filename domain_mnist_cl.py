import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.transforms.functional as TF


# ============================================================
#  Utilities: reproducibility
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
#  1. Dataset: Domain-Incremental MNIST (5 domains)
# ============================================================

class RotateTransform:
    """Transform custom untuk rotasi fixed angle (derajat)."""
    def __init__(self, angle):
        self.angle = angle

    def __call__(self, x):
        # x: PIL Image atau Tensor (dari torchvision)
        return TF.rotate(x, self.angle, fill=0)


class AddGaussianNoise:
    """Tambah noise Gaussian ke tensor (MNIST sudah di ToTensor: [0,1])."""
    def __init__(self, mean=0.0, std=0.2):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        # x: Tensor [C,H,W]
        noise = torch.randn_like(x) * self.std + self.mean
        x_noisy = x + noise
        return torch.clamp(x_noisy, 0.0, 1.0)


class GammaTransform:
    """Simple gamma correction: x -> x ** gamma."""
    def __init__(self, gamma=0.5):
        self.gamma = gamma

    def __call__(self, x):
        # x: Tensor [C,H,W]
        return torch.clamp(x ** self.gamma, 0.0, 1.0)


def get_domain_incremental_mnist_tasks(root='./data', batch_size=64):
    """
    Menghasilkan list tasks Domain-IL:
    - Task 1: MNIST original
    - Task 2: MNIST rotated +30 deg
    - Task 3: MNIST rotated -30 deg
    - Task 4: MNIST dengan Gaussian noise
    - Task 5: MNIST dengan gamma transform (high contrast / bright)
    Semua task punya label space 0-9 (single-head, num_classes=10).
    """
    # Base dataset tanpa transform, biar bisa dipakai lagi
    base_train = datasets.MNIST(root, train=True, download=True)
    base_test = datasets.MNIST(root, train=False, download=True)

    # Definisikan transform untuk tiap domain
    domain_transforms = [
        transforms.Compose([
            transforms.ToTensor(),  # Domain 1: original
        ]),
        transforms.Compose([
            RotateTransform(30),
            transforms.ToTensor(),
        ]),
        transforms.Compose([
            RotateTransform(-30),
            transforms.ToTensor(),
        ]),
        transforms.Compose([
            transforms.ToTensor(),
            AddGaussianNoise(mean=0.0, std=0.3),
        ]),
        transforms.Compose([
            transforms.ToTensor(),
            GammaTransform(gamma=0.5),
        ]),
    ]

    tasks = []

    # Untuk tiap domain, buat dataset baru dengan transform domain tersebut
    for t_idx, tform in enumerate(domain_transforms):
        train_dataset_t = datasets.MNIST(
            root, train=True, download=False, transform=tform
        )
        test_dataset_t = datasets.MNIST(
            root, train=False, download=False, transform=tform
        )

        train_loader = DataLoader(train_dataset_t, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset_t, batch_size=batch_size, shuffle=False)

        tasks.append((train_loader, test_loader))

    return tasks


# ============================================================
#  2. Model MLP sederhana
# ============================================================

class MLP(nn.Module):
    def __init__(self, input_dim=28 * 28, hidden_dim=256, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


# ============================================================
#  3. Fungsi training & evaluasi umum
# ============================================================

def eval_on_tasks(model, tasks, device):
    """
    Evaluasi model pada semua task (domain) di list `tasks`.
    tasks: list of (train_loader, test_loader)
    return: list akurasi [acc_task1, acc_task2, ...]
    """
    model.eval()
    accs = []
    with torch.no_grad():
        for _, test_loader in tasks:
            correct, total = 0, 0
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
            accs.append(correct / total)
    return accs


# ============================================================
#  4. Replay Buffer untuk Experience Replay
# ============================================================

class ReplayBuffer:
    def __init__(self, capacity=2000):
        self.capacity = capacity
        self.examples = []  # list of (x, y) tensor di CPU

    def __len__(self):
        return len(self.examples)

    def add_batch(self, x, y):
        for i in range(x.size(0)):
            self.examples.append((x[i].cpu(), y[i].cpu()))
        if len(self.examples) > self.capacity:
            self.examples = random.sample(self.examples, self.capacity)

    def sample(self, batch_size):
        if len(self.examples) == 0:
            return None, None
        batch = random.sample(self.examples, min(batch_size, len(self.examples)))
        x, y = zip(*batch)
        x = torch.stack(x)
        y = torch.stack(y)
        return x, y


# ============================================================
#  5. EWC (Elastic Weight Consolidation)
# ============================================================

def estimate_fisher(model, data_loader, device, max_batches=100):
    model.eval()
    fisher = {n: torch.zeros_like(p, device=device) for n, p in model.named_parameters()}

    count = 0
    for x, y in data_loader:
        x, y = x.to(device), y.to(device)
        model.zero_grad()

        logits = model(x)
        log_probs = torch.log_softmax(logits, dim=1)
        loss = torch.mean(torch.gather(log_probs, 1, y.view(-1, 1)))
        (-loss).backward()

        for (n, p) in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.detach() ** 2

        count += 1
        if count >= max_batches:
            break

    for n in fisher:
        fisher[n] /= max(count, 1)
    return fisher


class EWCWrapper:
    def __init__(self, model, lambda_ewc=1000.0, device='cuda'):
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.device = device

        self.prev_params = []
        self.prev_fishers = []

    def add_task(self, data_loader):
        params = {n: p.detach().clone() for n, p in self.model.named_parameters()}
        fisher = estimate_fisher(self.model, data_loader, self.device)
        self.prev_params.append(params)
        self.prev_fishers.append(fisher)

    def penalty(self):
        if len(self.prev_params) == 0:
            return torch.tensor(0.0, device=self.device)

        loss_ewc = 0.0
        for task_params, task_fisher in zip(self.prev_params, self.prev_fishers):
            for (n, p) in self.model.named_parameters():
                if n in task_fisher:
                    loss_ewc += (task_fisher[n] * (p - task_params[n]) ** 2).sum()

        return (self.lambda_ewc / 2.0) * loss_ewc


# ============================================================
#  6. Metode CL: Naive, Replay, EWC
# ============================================================

def continual_naive(tasks, num_epochs=3, lr=1e-3, device='cuda'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    all_acc = []
    seen_tasks = []

    for task_id, (train_loader, test_loader) in enumerate(tasks):
        print(f"=== [Naive] Training Domain Task {task_id + 1} ===")

        seen_tasks.append((train_loader, test_loader))

        for epoch in range(num_epochs):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)

                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

        accs = eval_on_tasks(model, seen_tasks, device=device)
        print(f"Acc after Domain Task {task_id + 1}: {accs}")
        all_acc.append(accs)

    return model, all_acc


def train_one_task_with_replay(
    model, optimizer, criterion,
    train_loader, buffer, device,
    replay_ratio=1.0
):
    model.train()
    for x_new, y_new in train_loader:
        x_new, y_new = x_new.to(device), y_new.to(device)

        if len(buffer) > 0:
            x_rep, y_rep = buffer.sample(int(x_new.size(0) * replay_ratio))
            x_rep, y_rep = x_rep.to(device), y_rep.to(device)
            x_total = torch.cat([x_new, x_rep], dim=0)
            y_total = torch.cat([y_new, y_rep], dim=0)
        else:
            x_total, y_total = x_new, y_new

        optimizer.zero_grad()
        logits = model(x_total)
        loss = criterion(logits, y_total)
        loss.backward()
        optimizer.step()

        buffer.add_batch(x_new.detach().cpu(), y_new.detach().cpu())


def continual_replay(tasks, num_epochs=3, lr=1e-3,
                     buffer_capacity=2000, replay_ratio=1.0,
                     device='cuda'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    buffer = ReplayBuffer(capacity=buffer_capacity)

    all_acc = []
    seen_tasks = []

    for task_id, (train_loader, test_loader) in enumerate(tasks):
        print(f"=== [Replay] Training Domain Task {task_id + 1} ===")

        seen_tasks.append((train_loader, test_loader))

        for epoch in range(num_epochs):
            train_one_task_with_replay(
                model, optimizer, criterion,
                train_loader, buffer,
                device=device,
                replay_ratio=replay_ratio
            )

        accs = eval_on_tasks(model, seen_tasks, device=device)
        print(f"Acc after Domain Task {task_id + 1}: {accs}")
        all_acc.append(accs)

    return model, all_acc


def continual_ewc(tasks, num_epochs=3, lr=1e-3,
                  lambda_ewc=1000.0, device='cuda'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    ewc = EWCWrapper(model, lambda_ewc=lambda_ewc, device=device)

    all_acc = []
    seen_tasks = []

    for task_id, (train_loader, test_loader) in enumerate(tasks):
        print(f"=== [EWC] Training Domain Task {task_id + 1} ===")

        seen_tasks.append((train_loader, test_loader))

        for epoch in range(num_epochs):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)

                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)

                loss_ewc = ewc.penalty()
                loss = loss + loss_ewc

                loss.backward()
                optimizer.step()

        ewc.add_task(train_loader)

        accs = eval_on_tasks(model, seen_tasks, device=device)
        print(f"Acc after Domain Task {task_id + 1}: {accs}")
        all_acc.append(accs)

    return model, all_acc


# ============================================================
#  7. Metrik: acc matrix, A_T, forgetting
# ============================================================

def build_acc_matrix(all_acc):
    T = len(all_acc)
    acc_matrix = np.full((T, T), np.nan, dtype=np.float32)
    for t in range(T):
        for k in range(len(all_acc[t])):
            acc_matrix[t, k] = all_acc[t][k]
    return acc_matrix


def compute_metrics(all_acc):
    acc_matrix = build_acc_matrix(all_acc)
    T = acc_matrix.shape[0]

    final_accs = acc_matrix[T - 1, :]
    A_T = np.nanmean(final_accs)

    F_list = []
    for k in range(T - 1):
        max_prev = np.nanmax(acc_matrix[:T - 1, k])
        last = acc_matrix[T - 1, k]
        F_list.append(max_prev - last)
    F = np.mean(F_list) if len(F_list) > 0 else 0.0

    return acc_matrix, A_T, F


def print_results(name, all_acc):
    acc_matrix, A_T, F = compute_metrics(all_acc)
    print(f"\n===== RESULTS: {name} (Domain-IL MNIST) =====")
    print("Accuracy matrix (rows: after domain t, cols: domain k):")
    print(acc_matrix)
    print(f"Final average accuracy A_T = {A_T:.4f}")
    print(f"Average forgetting F      = {F:.4f}")
    print("========================================\n")


# ============================================================
#  8. Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str,
                        choices=['naive', 'replay', 'ewc', 'all'],
                        default='all')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--buffer_capacity', type=int, default=2000)
    parser.add_argument('--replay_ratio', type=float, default=1.0)
    parser.add_argument('--lambda_ewc', type=float, default=1000.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    set_seed(args.seed)

    print("Loading Domain-Incremental MNIST tasks...")
    tasks = get_domain_incremental_mnist_tasks(batch_size=64)

    if args.method in ['naive', 'all']:
        model_naive, acc_naive = continual_naive(
            tasks,
            num_epochs=args.epochs,
            lr=args.lr,
            device=args.device
        )
        print_results("Naive", acc_naive)

    if args.method in ['replay', 'all']:
        model_replay, acc_replay = continual_replay(
            tasks,
            num_epochs=args.epochs,
            lr=args.lr,
            buffer_capacity=args.buffer_capacity,
            replay_ratio=args.replay_ratio,
            device=args.device
        )
        print_results("Replay", acc_replay)

    if args.method in ['ewc', 'all']:
        model_ewc, acc_ewc = continual_ewc(
            tasks,
            num_epochs=args.epochs,
            lr=args.lr,
            lambda_ewc=args.lambda_ewc,
            device=args.device
        )
        print_results("EWC", acc_ewc)


if __name__ == '__main__':
    main()
