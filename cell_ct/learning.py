"""Small 2.5D U-Net and deterministic CPU training."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .inspection import inspection_region
from .phantoms import load_manifest, read_scan

CONTEXT = 5
CHECKPOINT_SCHEMA = 1


def configure(seed: int, threads: int) -> None:
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def block(input_channels: int, output_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, padding=1),
        nn.GroupNorm(2, output_channels),
        nn.SiLU(),
        nn.Conv2d(output_channels, output_channels, 3, padding=1),
        nn.GroupNorm(2, output_channels),
        nn.SiLU(),
    )


class UNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shallow = block(CONTEXT, 8)
        self.deep = block(8, 12)
        self.bridge = block(12, 16)
        self.decode_deep = block(16 + 12, 12)
        self.decode_shallow = block(12 + 8, 8)
        self.output = nn.Conv2d(8, 1, 1)

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        shallow = self.shallow(volume)
        deep = self.deep(F.max_pool2d(shallow, 2))
        bridge = self.bridge(F.max_pool2d(deep, 2))
        up = F.interpolate(bridge, size=deep.shape[-2:], mode="bilinear", align_corners=False)
        rough = self.decode_deep(torch.cat((up, deep), dim=1))
        up = F.interpolate(rough, size=shallow.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.decode_shallow(torch.cat((up, shallow), dim=1)))


def windows(image: np.ndarray) -> np.ndarray:
    padding = CONTEXT // 2
    pad = np.pad(image, ((padding, padding), (0, 0), (0, 0)), mode="edge")
    sliced = np.lib.stride_tricks.sliding_window_view(pad, CONTEXT, axis=0)
    return np.ascontiguousarray((np.moveaxis(sliced, -1, 1) - 0.45) / 0.40)


@torch.inference_mode()
def learned_scores(model: UNet, image: np.ndarray, spacing: tuple[float, ...],
                   batch_size: int = 8) -> np.ndarray:
    model.eval()
    sample = torch.from_numpy(windows(image))
    output = torch.cat([model(part).sigmoid() for part in sample.split(batch_size)], dim=0)
    return output[:, 0].numpy() * inspection_region(image.shape, spacing)


def load_model(path: Path) -> UNet:
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported checkpoint schema")
    model = UNet()
    model.load_state_dict(checkpoint["weights"])
    return model.eval()


def _loss(logits: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    prob = logits.sigmoid()
    overlap = (prob * truth).sum()
    dice = (2 * overlap + 1) / (prob.sum() + truth.sum() + 1)
    entropy = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=logits.new_tensor(7.0))
    return entropy + (1 - dice)


def train(path: Path, run: Path, seed: int, epochs: int, threads: int) -> dict:
    if epochs < 1 or threads < 1:
        raise ValueError("Training needs at least one epoch and one thread")
    configure(seed, threads)
    rng = np.random.default_rng(seed)
    manifest = load_manifest(path)
    if manifest["schema"] == 2 and manifest["stage"] != "development":
        raise ValueError("Projection training requires the development manifest")
    projection_study = manifest["schema"] == 2
    scans = {}
    for split in ("train", "validation"):
        scans[split] = [read_scan(path, case) for case in manifest["cases"] if case["split"] == split]
    train_windows = [windows(scan.image) for scan in scans["train"]]
    validation_windows = [windows(scan.image) for scan in scans["validation"]]
    truth = [(scan.labels > 0).astype(np.float32) for scan in scans["train"]]
    positive = [np.flatnonzero(mask.any(axis=(1, 2))) for mask in truth]
    validation_truth = [(scan.labels > 0).astype(np.float32) for scan in scans["validation"]]
    model = UNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0003)
    run.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        samples = []
        for volume, present in enumerate(positive):
            random_slices = rng.integers(0, truth[volume].shape[0], size=3)
            focus = rng.choice(present, size=3) if present.size else rng.integers(
                0, truth[volume].shape[0], size=3
            )
            samples.extend((volume, int(z)) for z in np.concatenate((random_slices, focus)))
        order = rng.permutation(len(samples))
        loss_sum = 0.0
        for start in range(0, len(order), 12):
            selected = [samples[index] for index in order[start:start + 12]]
            image = torch.from_numpy(np.stack([train_windows[vol][z] for vol, z in selected]))
            label = torch.from_numpy(np.stack([truth[vol][z] for vol, z in selected])[:, None])
            if projection_study:
                flip = tuple(axis for axis in (-2, -1) if rng.integers(0, 2))
                if flip:
                    image = image.flip(flip)
                    label = label.flip(flip)
                image = image * float(rng.uniform(0.93, 1.07)) + float(rng.uniform(-0.03, 0.03))
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model(image), label)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(selected)
        scheduler.step()
        model.eval()
        intersection, denominator = 0, 0
        with torch.inference_mode():
            for image, label, scan in zip(validation_windows, validation_truth, scans["validation"]):
                roi = inspection_region(scan.image.shape, scan.spacing)
                logits = torch.cat([model(part) for part in torch.from_numpy(image).split(8)])
                mask = (logits[:, 0].numpy() >= 0) & roi
                intersection += np.count_nonzero(mask & (label > 0))
                denominator += int(mask.sum() + label.sum())
        validation_dice = 2 * intersection / max(denominator, 1)
        record = {"epoch": epoch, "loss": loss_sum / len(samples), "validation_dice": validation_dice}
        history.append(record)
        print(f"epoch {epoch:02d}  loss {record['loss']:.4f}  validation Dice {validation_dice:.4f}",
              flush=True)
        if validation_dice > best:
            best = validation_dice
            torch.save({"schema": CHECKPOINT_SCHEMA, "epoch": epoch, "weights": model.state_dict()},
                       run / "model.pt")
    result = {
        "profile": manifest["profile"],
        "dataset_seed": manifest["seed"],
        "torch_seed": seed,
        "threads": threads,
        "epochs": epochs,
        "training_volumes": len(scans["train"]),
        "validation_volumes": len(scans["validation"]),
        "samples_per_volume_per_epoch": 6,
        "parameters": sum(param.numel() for param in model.parameters()),
        "best_validation_dice": best,
        "history": history,
    }
    if projection_study:
        result["augmentation"] = "flips and global contrast/offset jitter"
    (run / "training.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
