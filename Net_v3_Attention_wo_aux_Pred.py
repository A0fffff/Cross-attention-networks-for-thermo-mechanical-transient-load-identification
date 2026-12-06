"""Predict loads with an ablated attention model and saved training statistics."""

from Net_v3_Attention_wo_aux import ABLATION_MODES, load_checkpoint_model
import torch
import pandas as pd
import numpy as np
import argparse
import sys
from pathlib import Path

script_dir = Path(__file__).resolve().parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))


def _features(path: Path, width: int):
    array = np.loadtxt(path)
    if array.ndim == 1:
        if width != 1:
            raise ValueError(f"Expected {width} columns in {path}")
        array = array.reshape(-1, 1)
    elif array.shape[1] == width:
        pass
    elif array.shape[0] == width:
        array = array.T
    else:
        raise ValueError(
            f"Expected {width} features in {path}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite values in {path}")
    return torch.tensor(array, dtype=torch.float32)


def predict(checkpoint_path: Path, strains_file: Path,
            thermal_file: Path | None = None, uq_file: Path | None = None,
            target_file: Path | None = None, output_file: Path | None = None,
            expected_mode: str | None = None):
    model, saved, _, actual_mode = load_checkpoint_model(
        checkpoint_path, expected_mode=expected_mode, device="cpu"
    )
    model.eval()
    stats = saved["normalization"]

    x = _features(strains_file, 20)
    lengths = [len(x)]

    if model.use_thermal:
        if thermal_file is None:
            raise ValueError(
                "thermal_file is required when model.use_thermal=True")
        z1 = _features(thermal_file, 3)
        lengths.append(len(z1))
        z1 = (z1 - stats["z1_mean"]) / stats["z1_std"]
    else:
        z1 = None

    if model.use_uncertainty:
        if uq_file is None:
            raise ValueError(
                "uq_file is required when model.use_uncertainty=True")
        z2 = _features(uq_file, 2)
        lengths.append(len(z2))
        z2 = (z2 - stats["z2_mean"]) / stats["z2_std"]
    else:
        z2 = None

    if len(set(lengths)) != 1:
        raise ValueError("Active input files have different sample counts")

    x = (x - stats["x_mean"]) / stats["x_std"]
    with torch.no_grad():
        normalized, attention = model(x, z1, z2, return_weights=True)
        prediction = normalized * stats["y_std"] + stats["y_mean"]
        prediction = prediction - prediction[0]

    result = pd.DataFrame({"Predicted": prediction[:, 0].numpy()})
    if target_file is not None:
        target = _features(target_file, 1)
        if len(target) != len(prediction):
            raise ValueError(
                "Target and input files have different sample counts")
        result["Real"] = target[:, 0].numpy()
        rel_l2 = float(
            torch.linalg.vector_norm(prediction - target)
            / torch.linalg.vector_norm(target).clamp_min(1e-8)
        )
        rmse = float(torch.sqrt(torch.mean((prediction - target) ** 2)))
        print(
            f"[Predict] mode={actual_mode} (use_thermal={model.use_thermal}, "
            f"use_uncertainty={model.use_uncertainty}) | "
            f"rel_L2={rel_l2:.4%}, RMSE={rmse:.4f}"
        )
    else:
        print(
            f"[Predict] mode={actual_mode} (use_thermal={model.use_thermal}, "
            f"use_uncertainty={model.use_uncertainty}) | samples={len(prediction)}"
        )

    if output_file is None:
        output_file = strains_file.parent / \
            f"Inference_Results_attention_{actual_mode}.xlsx"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_excel(output_file, index=False)
    print(f"Saved predictions to {output_file}")
    return result, attention


if __name__ == "__main__":
    # choose: "no_uq" (drop uq) or "no_th" (drop thermal)
    DEFAULT_MODE = "no_uq"

    parser = argparse.ArgumentParser(
        description="Run inference with an ablated attention checkpoint (no_uq / no_th / no_aux / full)."
    )
    parser.add_argument(
        "--mode",
        choices=tuple(ABLATION_MODES.keys()),
        default=DEFAULT_MODE,
        help="Ablation mode to evaluate. Used to pick default --checkpoint when omitted.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--case-dir", type=Path,
                        default=script_dir / "testdata" / "1")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-target", action="store_true")
    args = parser.parse_args()

    checkpoint = args.checkpoint or (
        script_dir / f"Net_Attention_v3_{args.mode}_amplitude_candidate.pth"
    )
    expected_mode = None if args.checkpoint is not None else args.mode
    case_dir = args.case_dir
    target = None if args.no_target else case_dir / "F_data.txt"
    thermal_file = case_dir / "Thermal_Coefs.txt"
    uq_file = case_dir / "uq_data.txt"

    predict(
        checkpoint,
        case_dir / "strains.txt",
        thermal_file if thermal_file.exists() else None,
        uq_file if uq_file.exists() else None,
        target,
        args.output,
        expected_mode=expected_mode,
    )
