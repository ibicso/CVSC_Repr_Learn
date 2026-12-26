import os
import random
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader, random_split

SEED = 42

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# training / tuning config (change only this block between runs)
RUN_NAME = "run13_sgd_mom09_lr3e-2_wd2e-4_ep480_cos"
OPTIMIZER = "sgd"  # "sgd", "adam", or "adamw"
EPOCHS = 480
BATCH_SIZE = 256
LR = 3e-2
MOMENTUM = 0.9  # used only when OPTIMIZER == "sgd"
BETAS = (0.9, 0.999)  # used for "adam" / "adamw"
WEIGHT_DECAY = 2e-4  # keeps cumulative L2 dose ~0.513, matching run12's 0.514
ETA_MIN = 3e-4
PATIENCE = 40  # relaxed proportionally for the 480-ep SGD cosine schedule
MIN_DELTA = 1e-4
RUN_TEST = False  # keep False during tuning to avoid leaking the test set


def set_seed(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    # keep python random reproducible inside DataLoader workers
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


class PatchDataset(torch.utils.data.Dataset):

    NEIGHBOR_OFFSETS = [
        (-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),           ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1)
    ]

    def __init__(self, dataset, patch_size=24, gap=6, jitter=2, color_drop_prob=0.5, pixelate_prob=0.5, transform=None):
        self.dataset = dataset
        self.transform = transform
        self.patch_size = patch_size
        self.gap = gap
        self.jitter = jitter
        self.color_drop_prob = color_drop_prob
        self.pixelate_prob = pixelate_prob

    def __len__(self):
        return len(self.dataset)

    def _crop_patch(self, image: torch.Tensor, cy: int, cx: int) -> torch.Tensor:
        half = self.patch_size // 2
        jy = random.randint(-self.jitter, self.jitter)
        jx = random.randint(-self.jitter, self.jitter)
        y = cy + jy
        x = cx + jx
        return image[:, y - half : y + half, x - half : x + half]

    #same preproccesed as the original paper
    def _preprocess_patch(self, patch: torch.Tensor) -> torch.Tensor:
        # color dropping: keep 1 random channel, replace other 2 with noise
        if random.random() < self.color_drop_prob:
            keep_c = random.randint(0, 2)
            noise = torch.randn_like(patch) * 0.05 + 0.5
            noise[keep_c] = patch[keep_c]
            patch = noise

        # random downsampling + upsampling (down to ~10x10 = 100 pixels)
        if random.random() < self.pixelate_prob:
            low_res = random.randint(10, self.patch_size - 4)
            p = patch.unsqueeze(0)  # (1, C, H, W)
            p = F.interpolate(p, size=(low_res, low_res), mode="bilinear", align_corners=False)
            p = F.interpolate(p, size=(self.patch_size, self.patch_size), mode="bilinear", align_corners=False)
            patch = p.squeeze(0)

        #inpatch mean subtraction (removes global brightness/color tone shortcuts)
        patch = patch - patch.mean(dim=(1, 2), keepdim=True)
        return patch

    def __getitem__(self, idx):
        image, _ = self.dataset[idx]
        if self.transform is not None:
            image = self.transform(image)

        _, H, W = image.size()
        cy, cx = H // 2, W // 2
        center_patch = self._crop_patch(image, cy, cx)
        label = random.randint(0, 7)#patch to be reconstructed
        offset = self.NEIGHBOR_OFFSETS[label]
        neighbor_cy = cy + offset[0] * (self.patch_size + self.gap)
        neighbor_cx = cx + offset[1] * (self.patch_size + self.gap)
        neighbor_patch = self._crop_patch(image, neighbor_cy, neighbor_cx)
        center_patch = self._preprocess_patch(center_patch)
        neighbor_patch = self._preprocess_patch(neighbor_patch)

        return center_patch, neighbor_patch, label


#IMPORTANT!! some of the convolution have been adapted since we are only using 96x96 images and 24x24 patches
class AlexNetSiameseModel(nn.Module):
    def __init__(self, num_classes=8):
        super(AlexNetSiameseModel, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=3, stride=1, padding=1),#1
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(96, 256, kernel_size=3, stride=1, padding=1),#2
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),#3
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),#4
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),#5
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((2, 2)),#needed to ensure output size is the same during pretraininig and downstream tasks
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 256),
            nn.ReLU(inplace=True)
        )


        self.predictionHead = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, patch1, patch2):
        features1 = self.encoder(patch1)
        features2 = self.encoder(patch2)
        feat_concat = torch.cat((features1, features2), dim=1)
        x = self.predictionHead(feat_concat)
        return x


if __name__ == "__main__":
    set_seed(SEED)
    print(f"Using device: {device} | SEED: {SEED}")

    transform = torchvision.transforms.Compose([
        #torchvision.transforms.Resize((96, 96)),
        torchvision.transforms.ToTensor(),
    ])

    # apply transform inside PatchDataset instead of relying on global scope
    stl10_dataset = torchvision.datasets.STL10(
        root="./data",
        split="unlabeled",
        download=True,
        transform=None
    )

    stl10_test_dataset = torchvision.datasets.STL10(
        root="./data",
        split="test",
        download=True,
        transform=None
    )

    # 90% train / 10% val split (90k / 10k on STL-10 unlabeled)
    val_ratio = 0.1
    val_size = int(len(stl10_dataset) * val_ratio)
    train_size = len(stl10_dataset) - val_size
    split_gen = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(stl10_dataset, [train_size, val_size], generator=split_gen)

    train_dataset = PatchDataset(train_subset, patch_size=24, gap=6, jitter=2, transform=transform)
    val_dataset = PatchDataset(val_subset, patch_size=24, gap=6, jitter=2, transform=transform)
    test_dataset = PatchDataset(stl10_test_dataset, patch_size=24, gap=6, jitter=2, transform=transform)

    ####TRAINING#######
    # tuned for RTX 5070 12GB VRAM: tiny 24x24 model uses <2GB at bs=256 (can bump to 512 if wanted)
    num_workers = 0
    pin_memory = device.type == "cuda"

    train_gen = torch.Generator().manual_seed(SEED)
    val_gen = torch.Generator().manual_seed(SEED)
    test_gen = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=train_gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,#re-seeded every epoch for consistent val comparison
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=val_gen,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=test_gen,
    )

    model = AlexNetSiameseModel(num_classes=8).to(device)
    criterion = nn.CrossEntropyLoss()

    if OPTIMIZER == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=LR,
            momentum=MOMENTUM,
            weight_decay=WEIGHT_DECAY,
        )
    elif OPTIMIZER == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=LR,
            betas=BETAS,
            weight_decay=WEIGHT_DECAY,
        )
    elif OPTIMIZER == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=LR,
            betas=BETAS,
            weight_decay=WEIGHT_DECAY,
        )
    else:
        raise ValueError(f"Unsupported OPTIMIZER: {OPTIMIZER}")
    # cosine decay damps momentum overshoot as training nears a plateau
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=ETA_MIN,
    )

    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, f"{RUN_NAME}_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc"])

    best_val_acc = -1.0
    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Starting Epoch {epoch + 1}/{EPOCHS} (lr={current_lr:.6f})")
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for i, (patch1, patch2, labels) in enumerate(train_loader):
            patch1 = patch1.to(device, non_blocking=pin_memory)
            patch2 = patch2.to(device, non_blocking=pin_memory)
            labels = labels.to(device, non_blocking=pin_memory)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(patch1, patch2)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            batch_size_curr = labels.size(0)
            running_loss += loss.item() * batch_size_curr
            preds = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += batch_size_curr

            if i % 100 == 0:
                avg_loss = running_loss / running_total
                avg_acc = 100.0 * running_correct / running_total
                print(f"Batch [{i + 1}/{len(train_loader)}], Loss: {avg_loss:.4f}, Acc: {avg_acc:.2f}%")

        train_loss = running_loss / running_total
        train_acc = 100.0 * running_correct / running_total

        # validation (same random patch draws every epoch)
        model.eval()
        val_running_loss = 0.0
        val_running_correct = 0
        val_total = 0

        val_gen.manual_seed(SEED)
        py_rng_state = random.getstate()
        if num_workers == 0:
            random.seed(SEED)

        with torch.no_grad():
            for patch1, patch2, labels in val_loader:
                patch1 = patch1.to(device, non_blocking=pin_memory)
                patch2 = patch2.to(device, non_blocking=pin_memory)
                labels = labels.to(device, non_blocking=pin_memory)

                outputs = model(patch1, patch2)
                loss = criterion(outputs, labels)

                batch_size_curr = labels.size(0)
                val_running_loss += loss.item() * batch_size_curr
                preds = outputs.argmax(dim=1)
                val_running_correct += (preds == labels).sum().item()
                val_total += batch_size_curr

        if num_workers == 0:
            random.setstate(py_rng_state)

        val_loss = val_running_loss / val_total
        val_acc = 100.0 * val_running_correct / val_total

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] | LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
        )

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                f"{current_lr:.8f}",
                f"{train_loss:.6f}",
                f"{train_acc:.4f}",
                f"{val_loss:.6f}",
                f"{val_acc:.4f}",
            ])

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "seed": SEED,
            "config": {
                "run_name": RUN_NAME,
                "optimizer": OPTIMIZER,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "momentum": MOMENTUM if OPTIMIZER == "sgd" else None,
                "betas": BETAS if OPTIMIZER in ("adam", "adamw") else None,
                "weight_decay": WEIGHT_DECAY,
                "eta_min": ETA_MIN,
            },
        }
        torch.save(checkpoint, os.path.join(save_dir, f"{RUN_NAME}_last.pt"))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(checkpoint, os.path.join(save_dir, f"{RUN_NAME}_best.pt"))
            print(f"Saved new best model (Val Acc: {best_val_acc:.2f}%)")

        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"No val_loss improvement for {epochs_no_improve}/{PATIENCE} epochs")
            if epochs_no_improve >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break

        scheduler.step()

    ####TEST#######
    if RUN_TEST:
        best_ckpt_path = os.path.join(save_dir, f"{RUN_NAME}_best.pt")
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(best_ckpt["model_state_dict"])
        print(f"Loaded best model from epoch {best_ckpt['epoch']} (Val Acc: {best_ckpt['val_acc']:.2f}%) for testing")

        model.eval()
        test_running_loss = 0.0
        test_running_correct = 0
        test_total = 0

        test_gen.manual_seed(SEED)
        py_rng_state = random.getstate()
        if num_workers == 0:
            random.seed(SEED)

        with torch.no_grad():
            for patch1, patch2, labels in test_loader:
                patch1 = patch1.to(device, non_blocking=pin_memory)
                patch2 = patch2.to(device, non_blocking=pin_memory)
                labels = labels.to(device, non_blocking=pin_memory)

                outputs = model(patch1, patch2)
                loss = criterion(outputs, labels)

                batch_size_curr = labels.size(0)
                test_running_loss += loss.item() * batch_size_curr
                preds = outputs.argmax(dim=1)
                test_running_correct += (preds == labels).sum().item()
                test_total += batch_size_curr

        if num_workers == 0:
            random.setstate(py_rng_state)

        test_loss = test_running_loss / test_total
        test_acc = 100.0 * test_running_correct / test_total
        print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
