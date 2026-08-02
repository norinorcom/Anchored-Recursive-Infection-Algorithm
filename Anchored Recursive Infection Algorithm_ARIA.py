import math
import random
import time
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running benchmark on device: {device}")

# =====================================================================
# 1. SYNTHETIC MAZE DATASET GENERATOR (8x8 Grid Navigation)
# =====================================================================
def generate_maze(size=8, obstacle_prob=0.25):
    """Generates an 8x8 maze grid and finds the optimal next move using BFS."""
    while True:
        grid = np.zeros((size, size), dtype=np.float32)
        obstacles = np.random.rand(size, size) < obstacle_prob
        grid[obstacles] = 1.0

        empty_cells = np.argwhere(grid == 0)
        if len(empty_cells) < 4:
            continue

        indices = np.random.choice(len(empty_cells), size=2, replace=False)
        start = tuple(empty_cells[indices[0]])
        goal = tuple(empty_cells[indices[1]])

        queue = deque([(start, [start])])
        visited = {start}
        path_found = None

        while queue:
            curr, path = queue.popleft()
            if curr == goal:
                path_found = path
                break

            r, c = curr
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] != 1.0 and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append(((nr, nc), path + [(nr, nc)]))

        if path_found and len(path_found) >= 3:
            grid[start] = 2.0  # Start marker
            grid[goal] = 3.0   # Goal marker

            next_move = path_found[1]
            target_idx = next_move[0] * size + next_move[1]
            return grid.flatten(), target_idx

def create_dataset_dict(num_samples=20000):
    """Creates a dictionary of solvable maze samples."""
    print(f"Generating {num_samples} solvable 8x8 mazes via BFS...")
    dataset = {}
    for i in range(num_samples):
        x, y = generate_maze()
        dataset[i] = (x, y)
    print("Dataset generation complete!")
    return dataset

class MazeTensorDataset(Dataset):
    def __init__(self, samples_dict):
        self.x_data = torch.tensor(np.array([item[0] for item in samples_dict.values()]), dtype=torch.float32)
        self.y_data = torch.tensor([item[1] for item in samples_dict.values()], dtype=torch.long)

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        return self.x_data[idx], self.y_data[idx]

# =====================================================================
# 2. TRANSFORMER ARCHITECTURE DEFINITION (5 PHYSICAL LAYERS)
# =====================================================================
class TransformerLayer(nn.Module):
    def __init__(self, d_model=128, nhead=4, d_ff=256):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        x_norm2 = self.norm2(x)
        x = x + self.ffn(x_norm2)
        return x

class BenchmarkTransformer(nn.Module):
    """Clean 5-Layer Sequential Transformer (No gradient breaks or detaches)."""
    def __init__(self, d_model=128, nhead=4, d_ff=256, num_layers=5):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.layers = nn.ModuleList([TransformerLayer(d_model, nhead, d_ff) for _ in range(num_layers)])
        self.norm_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_grid):
        x = self.input_proj(x_grid.unsqueeze(-1)) + self.pos_emb
        for layer in self.layers:
            x = layer(x)
        x = self.norm_final(x)
        logits = self.head(x).squeeze(-1) # Output logits for all 64 grid positions
        return logits

# =====================================================================
# 3. GLOBAL EVALUATION & REAL-TIME FEELING LOSS UTILITIES
# =====================================================================
def evaluate_global_accuracy(model, eval_loader, device):
    """Evaluates accuracy across the full 20,000 dataset in no_grad mode."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x_b, y_b in eval_loader:
            x_b, y_b = x_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True)
            logits = model(x_b)
            preds = logits.argmax(dim=-1)
            correct += (preds == y_b).sum().item()
            total += len(y_b)
    model.train()
    return (correct / total) * 100.0

def create_fake_representers(sample_dict):
    """
    Computes a single 'fake_input' (mean feature vector across all fraction samples)
    and 'fake_target_dist' (mean 1-hot target distribution across all fraction samples).
    """
    all_x = np.array([item[0] for item in sample_dict.values()])
    all_y = np.array([item[1] for item in sample_dict.values()])

    # Mean fake input vector (shape: 1 x 64)
    fake_input = torch.tensor(all_x.mean(axis=0, keepdims=True), dtype=torch.float32)

    # One-hot target probability distribution (shape: 1 x 64)
    y_tensor = torch.tensor(all_y, dtype=torch.long)
    fake_target_dist = F.one_hot(y_tensor, num_classes=64).float().mean(dim=0, keepdim=True)

    return fake_input, fake_target_dist

def get_realtime_feeling_loss(model, fake_input, fake_target_dist, device):
    """
    Ultra-fast (<1ms) single forward pass with no_grad on fake_input
    to calculate real-time feeling_loss after weight updates.
    """
    model.eval()
    with torch.no_grad():
        fake_input_dev = fake_input.to(device)
        fake_logits = model(fake_input_dev)
        log_probs = F.log_softmax(fake_logits, dim=-1)
        feeling_loss = F.kl_div(log_probs, fake_target_dist.to(device), reduction='batchmean').item()
    model.train()
    return feeling_loss

# =====================================================================
# 4. BENCHMARK EXECUTION ENGINE
# =====================================================================

# --- MODEL A: STANDARD BASELINE ---
def train_baseline_model(dataset, eval_loader, target_acc=95.0, batch_size=256):
    print("\n=======================================================")
    print("STARTING MODEL A: STANDARD BASELINE MODEL (FULL DATASET SGD)")
    print("=======================================================")

    full_dataset = MazeTensorDataset(dataset)
    train_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=True)

    model = BenchmarkTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    start_time = time.time()
    epoch = 0
    best_acc = 0.0

    while True:
        epoch += 1
        model.train()
        total_loss = 0.0

        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()

            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        acc = evaluate_global_accuracy(model, eval_loader, device)
        if acc > best_acc:
            best_acc = acc

        if epoch % 5 == 0 or acc >= target_acc:
            elapsed = time.time() - start_time
            print(f"Epoch [{epoch:03d}] | Loss: {avg_loss:.4f} | Global Acc: {acc:.2f}% | Time: {elapsed:.2f}s")

        if acc >= target_acc:
            elapsed_total = time.time() - start_time
            print(f"\n[TARGET REACHED] Baseline reached {target_acc}% accuracy in {epoch} epochs ({elapsed_total:.2f} seconds)!")
            return epoch, elapsed_total, best_acc

# --- MODEL A+: STANDARD BASELINE + REAL-TIME FEELING LOSS ---
def train_baseline_with_feeling_model(dataset, eval_loader, target_acc=95.0, batch_size=256):
    print("\n=======================================================")
    print("STARTING MODEL A+: BASELINE + REAL-TIME FEELING LOSS")
    print("=======================================================")

    full_dataset = MazeTensorDataset(dataset)
    train_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=True)

    model = BenchmarkTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Create fake representers on full dataset
    fake_input, fake_target_dist = create_fake_representers(dataset)
    feeling_loss = get_realtime_feeling_loss(model, fake_input, fake_target_dist, device)

    start_time = time.time()
    epoch = 0
    best_acc = 0.0

    while True:
        epoch += 1
        model.train()
        total_loss = 0.0

        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()

            logits = model(x_b)
            current_loss = criterion(logits, y_b)

            # Combine current batch loss with real-time feeling loss
            affected_loss = (current_loss + feeling_loss) / 2.0

            affected_loss.backward()
            optimizer.step()

            total_loss += current_loss.item()

            # REAL-TIME UPDATE: Re-pass fake_input through updated weights to update feeling_loss!
            feeling_loss = get_realtime_feeling_loss(model, fake_input, fake_target_dist, device)

        avg_loss = total_loss / len(train_loader)
        acc = evaluate_global_accuracy(model, eval_loader, device)
        if acc > best_acc:
            best_acc = acc

        if epoch % 5 == 0 or acc >= target_acc:
            elapsed = time.time() - start_time
            print(f"Epoch [{epoch:03d}] | Loss: {avg_loss:.4f} | Feeling Loss: {feeling_loss:.4f} | Global Acc: {acc:.2f}% | Time: {elapsed:.2f}s")

        if acc >= target_acc:
            elapsed_total = time.time() - start_time
            print(f"\n[TARGET REACHED] Baseline + Feeling Loss reached {target_acc}% accuracy in {epoch} epochs ({elapsed_total:.2f} seconds)!")
            return epoch, elapsed_total, best_acc

# --- MODEL B: INFECTION ENGINE ---
def train_infection_model(dataset, eval_loader, target_acc=95.0, batch_size=256, k_infect=1024, k_train=2048):
    print("\n=======================================================")
    print("STARTING MODEL B: INFECTION + COMPULSORY INDOCTRINATION ENGINE")
    print(f"k_infect = {k_infect} | k_train = {k_train} | Chunk per Loop = {k_infect + k_train}")
    print("=======================================================")

    infection_samples = dict(random.sample(list(dataset.items()), k=k_infect))

    model = BenchmarkTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    start_time = time.time()
    loop_idx = 0
    best_acc = 0.0

    while True:
        loop_idx += 1

        to_train_samples = dict(random.sample(list(dataset.items()), k=k_train))
        to_train_samples.update(infection_samples)

        fraction_dataset = MazeTensorDataset(to_train_samples)
        train_loader = DataLoader(fraction_dataset, batch_size=batch_size, shuffle=True)

        model.train()
        total_loss = 0.0

        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()

            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        acc = evaluate_global_accuracy(model, eval_loader, device)
        if acc > best_acc:
            best_acc = acc

        infection_samples = dict(random.sample(list(to_train_samples.items()), k=k_infect))

        if loop_idx % 5 == 0 or acc >= target_acc:
            elapsed = time.time() - start_time
            print(f"Loop [{loop_idx:03d}] | Loss: {avg_loss:.4f} | Global Acc: {acc:.2f}% | Time: {elapsed:.2f}s")

        if acc >= target_acc:
            elapsed_total = time.time() - start_time
            print(f"\n[TARGET REACHED] Infection Engine reached {target_acc}% accuracy in {loop_idx} loops ({elapsed_total:.2f} seconds)!")
            return loop_idx, elapsed_total, best_acc

# --- MODEL C: REAL-TIME FEELING LOSS + INFECTION ENGINE ---
def train_feeling_infection_model(dataset, eval_loader, target_acc=95.0, batch_size=256, k_infect=1024, k_train=2048):
    print("\n=======================================================")
    print("STARTING MODEL C: REAL-TIME FEELING LOSS + INFECTION ENGINE")
    print(f"k_infect = {k_infect} | k_train = {k_train} | Chunk per Loop = {k_infect + k_train}")
    print("=======================================================")

    infection_samples = dict(random.sample(list(dataset.items()), k=k_infect))

    model = BenchmarkTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    start_time = time.time()
    loop_idx = 0
    best_acc = 0.0

    while True:
        loop_idx += 1

        to_train_samples = dict(random.sample(list(dataset.items()), k=k_train))
        to_train_samples.update(infection_samples)

        fraction_dataset = MazeTensorDataset(to_train_samples)
        train_loader = DataLoader(fraction_dataset, batch_size=batch_size, shuffle=True)

        # 1. Create fake input (mean of features) and fake target distribution (mean target frequencies)
        fake_input, fake_target_dist = create_fake_representers(to_train_samples)

        # 2. Compute initial feeling loss
        feeling_loss = get_realtime_feeling_loss(model, fake_input, fake_target_dist, device)

        model.train()
        total_loss = 0.0

        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()

            logits = model(x_b)
            current_loss = criterion(logits, y_b)

            # Combine current batch loss with real-time feeling loss
            affected_loss = (current_loss + feeling_loss) / 2.0

            affected_loss.backward()
            optimizer.step()

            total_loss += current_loss.item()

            # 3. REAL-TIME UPDATE: Re-pass fake_input through updated weights to update feeling_loss!
            feeling_loss = get_realtime_feeling_loss(model, fake_input, fake_target_dist, device)

        avg_loss = total_loss / len(train_loader)
        acc = evaluate_global_accuracy(model, eval_loader, device)
        if acc > best_acc:
            best_acc = acc

        infection_samples = dict(random.sample(list(to_train_samples.items()), k=k_infect))

        if loop_idx % 5 == 0 or acc >= target_acc:
            elapsed = time.time() - start_time
            print(f"Loop [{loop_idx:03d}] | Loss: {avg_loss:.4f} | Feeling Loss: {feeling_loss:.4f} | Global Acc: {acc:.2f}% | Time: {elapsed:.2f}s")

        if acc >= target_acc:
            elapsed_total = time.time() - start_time
            print(f"\n[TARGET REACHED] Real-Time Feeling Loss Engine reached {target_acc}% accuracy in {loop_idx} loops ({elapsed_total:.2f} seconds)!")
            return loop_idx, elapsed_total, best_acc

# =====================================================================
# 5. RUN EXPERIMENTS & PRINT COMPARISON
# =====================================================================
if __name__ == "__main__":
    # Generate 20,000 mazes dataset
    dataset = create_dataset_dict(num_samples=20000)

    # Global evaluation loader across all 20,000 samples
    full_eval_dataset = MazeTensorDataset(dataset)
    eval_loader = DataLoader(full_eval_dataset, batch_size=512, shuffle=False)

    TARGET_ACCURACY = 90.0

    # 1. RUN MODEL A: Standard Full Dataset SGD
    ep_a, time_a, acc_a = train_baseline_model(dataset, eval_loader, target_acc=TARGET_ACCURACY, batch_size=256)

    # 2. RUN MODEL A+: Standard Baseline + Real-Time Feeling Loss
    ep_a_plus, time_a_plus, acc_a_plus = train_baseline_with_feeling_model(dataset, eval_loader, target_acc=TARGET_ACCURACY, batch_size=256)

    # 3. RUN MODEL B: Infection Engine (1024 compulsory indoctrination + 2048 fresh)
    ep_b, time_b, acc_b = train_infection_model(
        dataset,
        eval_loader,
        target_acc=TARGET_ACCURACY,
        batch_size=256,
        k_infect=3200,
        k_train=8320
    )

    # 4. RUN MODEL C: Real-Time Feeling Loss + Infection Engine
    ep_c, time_c, acc_c = train_feeling_infection_model(
        dataset,
        eval_loader,
        target_acc=TARGET_ACCURACY,
        batch_size=256,
        k_infect=512,
        k_train=5120
    )

    # Summary Results Comparison
    print("\n" + "="*70)
    print("FINAL BENCHMARK COMPARISON SUMMARY")
    print("="*70)
    print(f"Model A  (Baseline Standard SGD)     : Global Acc = {acc_a:.2f}% | Epochs = {ep_a:03d} | Time = {time_a:.2f}s")
    print(f"Model A+ (Baseline + Feeling Loss)   : Global Acc = {acc_a_plus:.2f}% | Epochs = {ep_a_plus:03d} | Time = {time_a_plus:.2f}s")
    print(f"Model B  (Infection Engine)          : Global Acc = {acc_b:.2f}% | Loops  = {ep_b:03d} | Time = {time_b:.2f}s")
    print(f"Model C  (Infection + Feeling Loss)  : Global Acc = {acc_c:.2f}% | Loops  = {ep_c:03d} | Time = {time_c:.2f}s")
    print("="*70)