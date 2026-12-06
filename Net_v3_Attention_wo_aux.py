import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


class ScalarTokenAttention(nn.Module):
    def __init__(self, x_dim: int, z_dim: int, hidden_dim: int = 32, num_heads: int = 4):
        super().__init__()
        if z_dim < 2 or hidden_dim % num_heads:
            raise ValueError(
                "Need at least two auxiliary tokens and divisible head width")
        self.z_dim = z_dim
        self.num_heads = num_heads
        self.query = nn.Linear(x_dim, hidden_dim)
        self.scalar_embedding = nn.Linear(1, hidden_dim)
        self.feature_identity = nn.Embedding(z_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True)
        self.output = nn.Linear(hidden_dim, x_dim)

    def forward(self, x: torch.Tensor, z: torch.Tensor, return_weights: bool = False):
        if x.ndim != 2 or z.ndim != 2 or x.shape[0] != z.shape[0] or z.shape[1] != self.z_dim:
            raise ValueError(
                f"Expected x=(batch, features), z=(batch, {self.z_dim})")
        q = self.query(x).unsqueeze(1)  # (batch, 1, hidden_dim)
        ids = torch.arange(self.z_dim, device=z.device)
        tokens = self.scalar_embedding(
            z.unsqueeze(-1)) + self.feature_identity(ids)
        # Per head, softmax runs over 3 thermal tokens or 2 uncertainty tokens.
        context, weights = self.attention(
            q, tokens, tokens,
            need_weights=return_weights,
            average_attn_weights=False,
        )
        result = self.output(context.squeeze(1))
        return (result, weights) if return_weights else result


ABLATION_MODES = {
    "no_uq": (True, False),    # keep thermal, drop uncertainty
    "no_th": (False, True),    # drop thermal, keep uncertainty
    "no_aux": (False, False),  # drop both
    "full": (True, True),      # keep both
}


def mode_from_flags(use_thermal: bool, use_uncertainty: bool) -> str:
    for mode, flags in ABLATION_MODES.items():
        if flags == (bool(use_thermal), bool(use_uncertainty)):
            return mode
    raise ValueError(
        f"Unsupported flags: use_thermal={use_thermal}, use_uncertainty={use_uncertainty}")


class BPPointNet(nn.Module):
    def __init__(self, input_dim: int = 20, output_dim: int = 1,
                 z1_dim: int = 3, z2_dim: int = 2, n1: int = 24, n2: int = 6,
                 use_thermal: bool = True, use_uncertainty: bool = True):
        super().__init__()
        self.use_thermal = bool(use_thermal)
        self.use_uncertainty = bool(use_uncertainty)
        self.fc1 = nn.Linear(input_dim, n1)
        self.fc2 = nn.Linear(n1, n2)
        self.fc3 = nn.Linear(n2, output_dim)
        self.relu = nn.ReLU()
        self.thermal1 = ScalarTokenAttention(
            n1, z1_dim) if self.use_thermal else None
        self.thermal2 = ScalarTokenAttention(
            n2, z1_dim) if self.use_thermal else None
        self.uncertainty1 = ScalarTokenAttention(
            n1, z2_dim) if self.use_uncertainty else None
        self.uncertainty2 = ScalarTokenAttention(
            n2, z2_dim) if self.use_uncertainty else None

    def forward(self, x: torch.Tensor, z1: torch.Tensor | None = None,
                z2: torch.Tensor | None = None, return_weights: bool = False):
        if self.use_thermal and z1 is None:
            raise ValueError("z1 (thermal features) is required when use_thermal=True")
        if self.use_uncertainty and z2 is None:
            raise ValueError("z2 (uncertainty features) is required when use_uncertainty=True")

        weights = {}
        h1 = self.relu(self.fc1(x))
        delta1 = 0
        if self.use_thermal:
            out = self.thermal1(h1, z1, return_weights)
            t1, weights["thermal1"] = out if return_weights else (out, None)
            delta1 = delta1 + t1
        if self.use_uncertainty:
            out = self.uncertainty1(h1, z2, return_weights)
            u1, weights["uncertainty1"] = out if return_weights else (
                out, None)
            delta1 = delta1 + u1
        h1 = h1 + delta1

        h2 = self.relu(self.fc2(h1))
        delta2 = 0
        if self.use_thermal:
            out = self.thermal2(h2, z1, return_weights)
            t2, weights["thermal2"] = out if return_weights else (out, None)
            delta2 = delta2 + t2
        if self.use_uncertainty:
            out = self.uncertainty2(h2, z2, return_weights)
            u2, weights["uncertainty2"] = out if return_weights else (
                out, None)
            delta2 = delta2 + u2
        prediction = self.fc3(h2 + delta2)
        return (prediction, weights) if return_weights else prediction


def load_checkpoint_model(checkpoint_path: Path, expected_mode: str | None = None,
                          device: torch.device | str = "cpu"):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = saved["model_state_dict"]
    keys = state_dict.keys()
    has_thermal = any(k.startswith("thermal1.") for k in keys)
    has_uncertainty = any(k.startswith("uncertainty1.") for k in keys)

    arch = dict(saved["architecture"])
    if "use_thermal" in arch and bool(arch["use_thermal"]) != has_thermal:
        raise ValueError(
            f"Checkpoint {checkpoint_path.name} metadata says use_thermal={arch['use_thermal']} "
            f"but weights have thermal={has_thermal}")
    if "use_uncertainty" in arch and bool(arch["use_uncertainty"]) != has_uncertainty:
        raise ValueError(
            f"Checkpoint {checkpoint_path.name} metadata says use_uncertainty={arch['use_uncertainty']} "
            f"but weights have uncertainty={has_uncertainty}")

    arch["use_thermal"] = has_thermal
    arch["use_uncertainty"] = has_uncertainty
    actual_mode = mode_from_flags(has_thermal, has_uncertainty)

    if expected_mode is not None and actual_mode != expected_mode:
        raise ValueError(
            f"Checkpoint {checkpoint_path.name} is mode '{actual_mode}' "
            f"(use_thermal={has_thermal}, use_uncertainty={has_uncertainty}), "
            f"not the requested mode '{expected_mode}'. Please retrain the '{expected_mode}' base model.")

    model = BPPointNet(**arch).to(device)
    model.load_state_dict(state_dict)
    return model, saved, arch, actual_mode


def _read_training_data(folder: Path):
    x = np.loadtxt(folder / "merged_strains_.txt").T
    z1 = np.loadtxt(folder / "merged_Thermal_Coefs.txt").T
    z2 = np.loadtxt(folder / "merged_uq_data.txt").T
    y = np.loadtxt(folder / "merged_F_data.txt").reshape(-1, 1)
    if x.shape[1:] != (20,) or z1.shape[1:] != (3,) or z2.shape[1:] != (2,):
        raise ValueError(
            f"Unexpected feature shapes: {x.shape}, {z1.shape}, {z2.shape}")
    if len({len(x), len(z1), len(z2), len(y)}) != 1:
        raise ValueError(
            "Training inputs and targets have different sample counts")
    if not all(np.isfinite(a).all() for a in (x, z1, z2, y)):
        raise ValueError("Training data contains non-finite values")
    return [torch.tensor(a, dtype=torch.float32) for a in (x, z1, z2, y)]


def _statistics(training_tensors):
    result = {}
    for name, tensor in zip(("x", "z1", "z2", "y"), training_tensors):
        result[name + "_mean"] = tensor.mean(dim=0)
        result[name + "_std"] = tensor.std(dim=0,
                                           unbiased=False).clamp_min(1e-8)
    return result


def _normalize(tensors, stats):
    return [(tensor - stats[name + "_mean"]) / stats[name + "_std"]
            for name, tensor in zip(("x", "z1", "z2", "y"), tensors)]


def _relative_l2(prediction, target):
    return float(torch.linalg.vector_norm(prediction - target) /
                 torch.linalg.vector_norm(target).clamp_min(1e-8))


def train(data_dir: Path, checkpoint_path: Path, metrics_path: Path, epochs: int = 4500,
          patience: int = 4500, seed: int = 42, device_name: str = "cpu",
          use_uncertainty: bool = False, use_thermal: bool = True):
    mode = mode_from_flags(use_thermal, use_uncertainty)
    print(
        f"[Train] mode={mode} (use_thermal={use_thermal}, use_uncertainty={use_uncertainty}) "
        f"-> checkpoint={checkpoint_path.name}, metrics={metrics_path.name}",
        flush=True,
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device_name)
    arrays = _read_training_data(data_dir)
    if len(arrays[0]) != 4000:
        raise ValueError(
            "Expected 4000 samples; define a new split for a different dataset")

    # Keep the original last 400 samples as the held-out test set.
    # The final 400 of the former training segment form a validation set.
    splits = {"train": slice(0, 3200), "val": slice(3200, 3600),
              "test": slice(3600, 4000)}
    stats = _statistics([array[splits["train"]] for array in arrays])
    normalized = _normalize(arrays, stats)
    sets = {name: [tensor[sl].to(device) for tensor in normalized]
            for name, sl in splits.items()}
    model = BPPointNet(use_thermal=use_thermal,
                       use_uncertainty=use_uncertainty).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best_state = None
    wait = 0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        x, z1, z2, y = sets["train"]
        loss = criterion(
            model(x, z1 if use_thermal else None, z2 if use_uncertainty else None), y)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            x, z1, z2, y = sets["val"]
            val_loss = float(
                criterion(
                    model(x, z1 if use_thermal else None,
                          z2 if use_uncertainty else None),
                    y,
                )
            )
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if epoch == 1 or epoch % 100 == 0:
            print(
                f"Epoch {epoch}: train MSE={float(loss):.6g}, val MSE={val_loss:.6g}")
        if wait >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        x, z1, z2, _ = sets["test"]
        prediction = (
            model(x, z1 if use_thermal else None, z2 if use_uncertainty else None).cpu()
            * stats["y_std"]
            + stats["y_mean"]
        )
    target = arrays[3][splits["test"]]
    metrics = {
        "mode": mode,
        "use_thermal": model.use_thermal,
        "use_uncertainty": model.use_uncertainty,
        "seed": seed,
        "train_count": 3200,
        "validation_count": 400,
        "test_count": 400,
        "best_epoch": best_epoch,
        "relative_l2_test": _relative_l2(prediction, target),
        "rmse_test": float(torch.sqrt(torch.mean((prediction - target) ** 2))),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state,
                "normalization": {k: v.cpu() for k, v in stats.items()},
                "architecture": {
                    "input_dim": 20,
                    "output_dim": 1,
                    "z1_dim": 3,
                    "z2_dim": 2,
                    "n1": 24,
                    "n2": 6,
                    "use_thermal": model.use_thermal,
                    "use_uncertainty": model.use_uncertainty,
                },
                "metrics": metrics,
                }, checkpoint_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    DEFAULT_MODE = "no_uq"  # choose: "no_uq" (drop uq) or "no_th" (drop thermal)

    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train ablation variants of Net_v3_Attention (no_uq / no_th / no_aux / full)."
    )
    parser.add_argument(
        "--mode",
        choices=tuple(ABLATION_MODES.keys()),
        default=DEFAULT_MODE,
        help="Ablation mode: 'no_uq' drops uncertainty, 'no_th' drops thermal.",
    )
    parser.add_argument("--data-dir", type=Path, default=script_dir)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=4500)
    parser.add_argument("--patience", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    use_thermal, use_uncertainty = ABLATION_MODES[args.mode]
    checkpoint = args.checkpoint or (script_dir / f"Net_Attention_v3_{args.mode}_base.pth")
    metrics = args.metrics or (script_dir / f"Net_Attention_v3_{args.mode}_metrics.json")

    train(
        args.data_dir,
        checkpoint,
        metrics,
        args.epochs,
        args.patience,
        args.seed,
        args.device,
        use_uncertainty=use_uncertainty,
        use_thermal=use_thermal,
    )
