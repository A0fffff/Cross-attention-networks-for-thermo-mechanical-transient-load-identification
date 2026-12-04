"""Standalone training and evaluation script for baseline and ablation models.

Does not modify Net_v3_Attention.py or Net_v3_AmplitudeAdapt.py.
All outputs are saved inside ./baseline_results/.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from Net_v3_Attention import (
    BPPointNet,
    ScalarTokenAttention,
    _normalize,
    _read_training_data,
    _relative_l2,
    _statistics,
)


# ---------------------------------------------------------
# 1. Baseline & Ablation Model Definitions
# ---------------------------------------------------------


class ConcatMLP(nn.Module):
    """Direct feature concatenation MLP with the same FC backbone."""

    def __init__(self, input_dim: int = 20, output_dim: int = 1,
                 z1_dim: int = 3, z2_dim: int = 2, n1: int = 24, n2: int = 6):
        super().__init__()
        total_in = input_dim + z1_dim + z2_dim
        self.net = nn.Sequential(
            nn.Linear(total_in, n1),
            nn.ReLU(),
            nn.Linear(n1, n2),
            nn.ReLU(),
            nn.Linear(n2, output_dim),
        )

    def forward(self, x: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor):
        return self.net(torch.cat([x, z1, z2], dim=-1))


class NoThermalAttnNet(nn.Module):
    """Ablation model: removes thermal cross-attention, keeps uncertainty branch."""

    def __init__(self, input_dim: int = 20, output_dim: int = 1,
                 z1_dim: int = 3, z2_dim: int = 2, n1: int = 24, n2: int = 6):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, n1)
        self.fc2 = nn.Linear(n1, n2)
        self.fc3 = nn.Linear(n2, output_dim)
        self.relu = nn.ReLU()
        self.uncertainty1 = ScalarTokenAttention(n1, z2_dim)
        self.uncertainty2 = ScalarTokenAttention(n2, z2_dim)

    def forward(self, x: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor):
        h1 = self.relu(self.fc1(x))
        h1 = h1 + self.uncertainty1(h1, z2)
        h2 = self.relu(self.fc2(h1))
        h2 = h2 + self.uncertainty2(h2, z2)
        return self.fc3(h2)


class Load1DCNN(nn.Module):
    """1D-CNN sequence-to-sequence baseline for dynamic load identification."""

    def __init__(self, input_dim: int = 20, output_dim: int = 1,
                 z1_dim: int = 3, z2_dim: int = 2,
                 hidden_channels: int = 32, kernel_size: int = 5,
                 train_seq_len: int = 400):
        super().__init__()
        total_in = input_dim + z1_dim + z2_dim
        pad = kernel_size // 2
        self.train_seq_len = train_seq_len
        self.conv = nn.Sequential(
            nn.Conv1d(total_in, hidden_channels,
                      kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels // 2,
                      kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.Conv1d(hidden_channels // 2, output_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor):
        feats = torch.cat([x, z1, z2], dim=-1)
        n_samples, c_dim = feats.shape
        if n_samples > self.train_seq_len and n_samples % self.train_seq_len == 0:
            batch_size = n_samples // self.train_seq_len
            seq = feats.view(batch_size, self.train_seq_len, c_dim)
        else:
            seq = feats.unsqueeze(0)
        out = self.conv(seq.transpose(1, 2)).transpose(1, 2)
        return out.reshape(n_samples, -1)


class LoadBiLSTM(nn.Module):
    """BiLSTM sequence-to-sequence baseline for dynamic load identification."""

    def __init__(self, input_dim: int = 20, output_dim: int = 1,
                 z1_dim: int = 3, z2_dim: int = 2,
                 hidden_size: int = 16, num_layers: int = 2,
                 train_seq_len: int = 400):
        super().__init__()
        total_in = input_dim + z1_dim + z2_dim
        self.train_seq_len = train_seq_len
        self.lstm = nn.LSTM(
            input_size=total_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(hidden_size * 2, output_dim)

    def forward(self, x: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor):
        feats = torch.cat([x, z1, z2], dim=-1)
        n_samples, c_dim = feats.shape
        if n_samples > self.train_seq_len and n_samples % self.train_seq_len == 0:
            batch_size = n_samples // self.train_seq_len
            seq = feats.view(batch_size, self.train_seq_len, c_dim)
        else:
            seq = feats.unsqueeze(0)
        h, _ = self.lstm(seq)
        return self.head(h).reshape(n_samples, -1)


MODEL_REGISTRY = {
    "concat_mlp": ConcatMLP,
    "no_thermal_attn": NoThermalAttnNet,
    "cnn1d": Load1DCNN,
    "bilstm": LoadBiLSTM,
    "mhca": BPPointNet,
}

SEQUENTIAL_MODELS = {"cnn1d", "bilstm"}


# ---------------------------------------------------------
# 2. Helper Functions
# ---------------------------------------------------------


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def read_matrix(path: Path, expected_cols: int) -> torch.Tensor:
    arr = np.loadtxt(path, ndmin=2)
    if arr.shape[1] == expected_cols:
        pass
    elif arr.shape[0] == expected_cols:
        arr = arr.T
    else:
        raise ValueError(
            f"Expected {expected_cols} columns in {path}, got {arr.shape}")
    return torch.as_tensor(arr, dtype=torch.float32)


def compute_nrmse_pct(pred: np.ndarray, target: np.ndarray) -> float:
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    amp = float(np.max(target) - np.min(target))
    return rmse / max(amp, 1e-8) * 100.0


def compute_rel_l2_pct(pred: np.ndarray, target: np.ndarray) -> float:
    num = float(np.linalg.norm(pred - target))
    den = float(np.linalg.norm(target))
    return num / max(den, 1e-8) * 100.0


# ---------------------------------------------------------
# 3. Stage 1 (Base Training) + Stage 2 (Amplitude Adapt)
# ---------------------------------------------------------


def train_stage1_and_stage2(
    model_name: str,
    data_dir: Path,
    output_dir: Path,
    device: torch.device,
    epochs_stage1: int = 4500,
    patience_stage1: int = 1500,
    epochs_stage2: int = 1500,
    run_stage2: bool = True,
    seed: int = 42,
):
    set_seed(seed)
    arrays = _read_training_data(data_dir)
    if len(arrays[0]) != 4000:
        raise ValueError("Expected 4000 samples in merged training files.")

    splits = {"train": slice(0, 3200), "val": slice(
        3200, 3600), "test": slice(3600, 4000)}
    stats_cpu = _statistics([a[splits["train"]] for a in arrays])
    stats = {k: v.to(device) for k, v in stats_cpu.items()}
    normalized = _normalize(arrays, stats_cpu)
    sets = {
        name: [t[sl].to(device) for t in normalized]
        for name, sl in splits.items()
    }

    model = MODEL_REGISTRY[model_name]().to(device)
    num_params = count_parameters(model)
    print(
        f"\n========== Training [{model_name}] (Params: {num_params}) ==========")

    # --- Stage 1: Base Training ---
    optimizer = torch.optim.Adam(
        model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    best_val = float("inf")
    best_state = None
    best_epoch_s1 = 0
    wait = 0

    for epoch in range(1, epochs_stage1 + 1):
        model.train()
        optimizer.zero_grad()
        x_tr, z1_tr, z2_tr, y_tr = sets["train"]
        loss = criterion(model(x_tr, z1_tr, z2_tr), y_tr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            x_va, z1_va, z2_va, y_va = sets["val"]
            val_loss = float(criterion(model(x_va, z1_va, z2_va), y_va))

        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_epoch_s1 = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if epoch == 1 or epoch % 500 == 0:
            print(
                f"[Stage 1 | {model_name}] Epoch {epoch:4d} | train={float(loss):.6g}, val={val_loss:.6g}")
        if wait >= patience_stage1:
            print(
                f"[Stage 1 | {model_name}] Early stopped at epoch {epoch} (best={best_epoch_s1})")
            break

    model.load_state_dict(best_state)
    best_epoch_s2 = 0

    # --- Stage 2: Amplitude Adaptation (same protocol as Net_v3_AmplitudeAdapt.py) ---
    if run_stage2:
        set_seed(seed)
        x_raw, z1_raw, z2_raw, y_raw = [a.to(device) for a in arrays]
        tr, va = splits["train"], splits["val"]
        yrms = torch.sqrt(torch.mean(y_raw[tr] ** 2))
        small_scales = torch.tensor(
            [0.025, 0.05, 0.1, 0.25, 0.5], device=device)
        low_weight = 0.03
        opt2 = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

        def pred_phys(x0, t0, u0):
            return (
                model(
                    (x0 - stats["x_mean"]) / stats["x_std"],
                    (t0 - stats["z1_mean"]) / stats["z1_std"],
                    (u0 - stats["z2_mean"]) / stats["z2_std"],
                )
                * stats["y_std"]
                + stats["y_mean"]
            )

        best_score = float("inf")
        best_state_s2 = {k: v.detach().cpu().clone()
                         for k, v in model.state_dict().items()}
        is_seq = model_name in SEQUENTIAL_MODELS
        num_tr_trajs = 3200 // 400

        for epoch in range(1, epochs_stage2 + 1):
            model.train()
            opt2.zero_grad()

            if is_seq:
                # Sample one scale per trajectory to preserve temporal continuity
                traj_sc = small_scales[torch.randint(
                    len(small_scales), (num_tr_trajs, 1), device=device)]
                sc = traj_sc.repeat_interleave(400, dim=0)
            else:
                sc = small_scales[torch.randint(
                    len(small_scales), (len(x_raw[tr]), 1), device=device)]

            full = pred_phys(x_raw[tr], z1_raw[tr], z2_raw[tr])
            low = pred_phys(x_raw[tr] * sc, z1_raw[tr], z2_raw[tr])
            full_loss = torch.mean(((full - y_raw[tr]) / yrms) ** 2)
            low_loss = torch.mean(((low - y_raw[tr] * sc) / (yrms * sc)) ** 2)
            loss2 = full_loss + low_weight * low_loss
            loss2.backward()
            opt2.step()

            if epoch % 25 == 0 or epoch == 1:
                model.eval()
                with torch.no_grad():
                    vf = pred_phys(x_raw[va], z1_raw[va], z2_raw[va])
                    vfl = float(torch.mean(((vf - y_raw[va]) / yrms) ** 2))
                    vls = []
                    for s in small_scales:
                        vl = pred_phys(x_raw[va] * s, z1_raw[va], z2_raw[va])
                        vls.append(
                            float(torch.mean(((vl - y_raw[va] * s) / (yrms * s)) ** 2)))
                    score = vfl + low_weight * float(np.mean(vls))

                if score < best_score - 1e-8:
                    best_score = score
                    best_epoch_s2 = epoch
                    best_state_s2 = {k: v.detach().cpu().clone()
                                     for k, v in model.state_dict().items()}

                if epoch == 1 or epoch % 500 == 0:
                    print(
                        f"[Stage 2 | {model_name}] Epoch {epoch:4d} | loss={float(loss2):.6f}, val_score={score:.6f}")

        model.load_state_dict(best_state_s2)

    # Save checkpoint
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"baseline_{model_name}.pth"
    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "normalization": stats_cpu,
            "num_params": num_params,
            "best_epoch_stage1": best_epoch_s1,
            "best_epoch_stage2": best_epoch_s2,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint to {ckpt_path}")

    # Evaluate on held-out split (3600:4000)
    model.eval()
    with torch.no_grad():
        x_te, z1_te, z2_te, _ = sets["test"]
        pred_te = (model(x_te, z1_te, z2_te).cpu() *
                   stats_cpu["y_std"] + stats_cpu["y_mean"]).numpy().reshape(-1)
    target_te = arrays[3][splits["test"]].numpy().reshape(-1)
    heldout_nrmse = compute_nrmse_pct(pred_te, target_te)
    heldout_rel_l2 = compute_rel_l2_pct(pred_te, target_te)

    return model, stats, {
        "model_name": model_name,
        "params": num_params,
        "best_epoch_s1": best_epoch_s1,
        "best_epoch_s2": best_epoch_s2,
        "heldout_nrmse_pct": heldout_nrmse,
        "heldout_rel_l2_pct": heldout_rel_l2,
    }


# ---------------------------------------------------------
# 4. Evaluation on Test Cases + Inference Timing
# ---------------------------------------------------------


def evaluate_on_cases(
    model: nn.Module,
    model_name: str,
    stats: dict,
    data_dir: Path,
    test_cases: list,
    output_dir: Path,
    device: torch.device,
):
    model.eval()
    case_metrics = {}

    for case_id in test_cases:
        case_dir = data_dir / "testdata" / str(case_id)
        if not case_dir.exists():
            print(f"Warning: {case_dir} not found, skipping case {case_id}.")
            continue

        cx = read_matrix(case_dir / "strains.txt", 20).to(device)
        ct = read_matrix(case_dir / "Thermal_Coefs.txt", 3).to(device)
        cu_path = case_dir / "uq_data.txt"
        if cu_path.exists():
            cu = read_matrix(cu_path, 2).to(device)
        else:
            cu = torch.ones((len(cx), 2), dtype=torch.float32, device=device)

        x_in = (cx - stats["x_mean"]) / stats["x_std"]
        z1_in = (ct - stats["z1_mean"]) / stats["z1_std"]
        z2_in = (cu - stats["z2_mean"]) / stats["z2_std"]

        # Warm-up and measure inference time (average over 50 runs)
        with torch.no_grad():
            _ = model(x_in, z1_in, z2_in)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                pred_norm = model(x_in, z1_in, z2_in)
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) / 50.0 * 1000.0

        pred = (pred_norm * stats["y_std"] +
                stats["y_mean"]).cpu().numpy().reshape(-1)

        f_path = case_dir / "F_data.txt"
        if f_path.exists():
            real = np.loadtxt(f_path).reshape(-1)
            nrmse_pct = compute_nrmse_pct(pred, real)
            rel_l2_pct = compute_rel_l2_pct(pred, real)
            case_metrics[f"case{case_id}_nrmse_pct"] = nrmse_pct
            case_metrics[f"case{case_id}_rel_l2_pct"] = rel_l2_pct
            case_metrics[f"case{case_id}_infer_ms"] = infer_ms
            print(
                f"[{model_name} | Case {case_id}] "
                f"NRMSE={nrmse_pct:.2f}%, RelL2={rel_l2_pct:.2f}%, Infer={infer_ms:.3f} ms"
            )

            # Save prediction curve in E16.8 scientific notation for plotting
            df_pred = pd.DataFrame(
                {"Real": real, "Prediction": pred, "AbsError": np.abs(pred - real)})
            df_pred.to_csv(
                output_dir / f"pred_{model_name}_case{case_id}.csv",
                index=False,
                float_format="%.8e",
            )
        else:
            case_metrics[f"case{case_id}_infer_ms"] = infer_ms

    return case_metrics


# ---------------------------------------------------------
# 5. Main Execution (Simple Configuration, No argparse)
# ---------------------------------------------------------


if __name__ == "__main__":
    DATA_DIR = Path(__file__).resolve().parent
    OUTPUT_DIR = DATA_DIR / "baseline_results"

    # Choose models to run: "concat_mlp", "no_thermal_attn", "cnn1d", "bilstm"
    # (You can also add "mhca" here if you want to verify it in the exact same loop)
    MODELS_TO_RUN = ["concat_mlp", "no_thermal_attn", "cnn1d", "bilstm"]

    # Test case folder indices under ./testdata/<id>/
    TEST_CASES = [1, 2]

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {DEVICE}")

    summary_rows = []
    for name in MODELS_TO_RUN:
        model, stats, row = train_stage1_and_stage2(
            model_name=name,
            data_dir=DATA_DIR,
            output_dir=OUTPUT_DIR,
            device=DEVICE,
            epochs_stage1=4500,
            patience_stage1=1500,
            epochs_stage2=1500,
            run_stage2=True,
            seed=42,
        )
        case_res = evaluate_on_cases(
            model=model,
            model_name=name,
            stats=stats,
            data_dir=DATA_DIR,
            test_cases=TEST_CASES,
            output_dir=OUTPUT_DIR,
            device=DEVICE,
        )
        row.update(case_res)
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    summary_csv = OUTPUT_DIR / "baseline_summary.csv"
    df_summary.to_csv(summary_csv, index=False, float_format="%.8e")
    print("\n================ Summary Table ================")
    print(df_summary.to_string(index=False))
    print(f"\nAll baseline results saved to: {summary_csv}")
