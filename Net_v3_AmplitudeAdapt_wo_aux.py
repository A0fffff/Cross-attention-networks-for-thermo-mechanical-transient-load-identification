import argparse
import json
import pathlib
import sys

project = pathlib.Path(__file__).resolve().parent
if str(project) not in sys.path:
    sys.path.insert(0, str(project))

import numpy as np
import torch

from Net_v3_Attention_wo_aux import (
    ABLATION_MODES,
    _read_training_data,
    load_checkpoint_model,
)


def adapt(
    base_path: pathlib.Path,
    output_path: pathlib.Path | None = None,
    expected_mode: str | None = None,
    epochs: int = 1500,
    seed: int = 42,
    device_name: str | None = None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(
        device_name if device_name is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, base, arch, actual_mode = load_checkpoint_model(
        base_path, expected_mode=expected_mode, device=device
    )
    if output_path is None:
        output_path = project / f"Net_Attention_v3_{actual_mode}_amplitude_candidate.pth"
    print(
        f"[AmplitudeAdapt] mode={actual_mode} "
        f"(use_thermal={model.use_thermal}, use_uncertainty={model.use_uncertainty}) "
        f"| base={base_path.name} -> output={output_path.name}",
        flush=True,
    )

    stats = {k: v.to(device) for k, v in base["normalization"].items()}
    x, zt, zu, y = [a.to(device) for a in _read_training_data(project)]
    tr = slice(0, 3200)
    va = slice(3200, 3600)
    te = slice(3600, 4000)
    yrms = torch.sqrt(torch.mean(y[tr] ** 2))
    small_scales = torch.tensor([0.025, 0.05, 0.1, 0.25, 0.5], device=device)
    low_weight = 0.03
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

    def pred(x0, t0=None, u0=None):
        x_norm = (x0 - stats["x_mean"]) / stats["x_std"]
        t_norm = (t0 - stats["z1_mean"]) / stats["z1_std"] if model.use_thermal else None
        u_norm = (u0 - stats["z2_mean"]) / stats["z2_std"] if model.use_uncertainty else None
        return model(x_norm, t_norm, u_norm) * stats["y_std"] + stats["y_mean"]

    best = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        sc = small_scales[torch.randint(
            len(small_scales), (len(x[tr]), 1), device=device
        )]
        full = pred(x[tr], zt[tr], zu[tr])
        low = pred(x[tr] * sc, zt[tr], zu[tr])
        full_loss = torch.mean(((full - y[tr]) / yrms) ** 2)
        low_loss = torch.mean(((low - y[tr] * sc) / (yrms * sc)) ** 2)
        loss = full_loss + low_weight * low_loss
        loss.backward()
        opt.step()
        if epoch % 25 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                vf = pred(x[va], zt[va], zu[va])
                vfl = float(torch.mean(((vf - y[va]) / yrms) ** 2))
                vls = []
                for s in small_scales:
                    vl = pred(x[va] * s, zt[va], zu[va])
                    vls.append(float(torch.mean(((vl - y[va] * s) / (yrms * s)) ** 2)))
                vlm = float(np.mean(vls))
                score = vfl + low_weight * vlm
            if score < best - 1e-8:
                best = score
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                wait = 0
            else:
                wait += 25
            if epoch % 100 == 0 or epoch == 1:
                print(
                    f"epoch={epoch} train={float(loss):.6f} val_full={vfl:.6f} val_low={vlm:.6f}",
                    flush=True,
                )
            if wait >= 3000:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid finite validation score.")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        result = {
            "mode": actual_mode,
            "use_thermal": model.use_thermal,
            "use_uncertainty": model.use_uncertainty,
            "seed": seed,
            "train_count": 3200,
            "validation_count": 400,
            "test_count": 400,
            "base_checkpoint": base_path.name,
            "base_checkpoint_best_epoch": base["metrics"]["best_epoch"],
            "best_epoch": best_epoch,
            "validation_score": best,
            "low_weight": low_weight,
            "learning_rate": 1e-4,
            "small_load_factors": [float(v) for v in small_scales.cpu()],
        }
        for label, s in [("full", 1.0), ("low", 0.025)]:
            p = pred(x[te] * s, zt[te], zu[te])
            tar = y[te] * s
            result["test_" + label] = float(
                torch.linalg.vector_norm(p - tar) / torch.linalg.vector_norm(tar)
            )
        d = project / "testdata" / "7"
        cx = torch.tensor(np.loadtxt(d / "strains.txt").T, dtype=torch.float32, device=device)
        ct = (
            torch.tensor(np.loadtxt(d / "Thermal_Coefs.txt"), dtype=torch.float32, device=device)
            if model.use_thermal
            else None
        )
        cu = (
            torch.tensor(np.loadtxt(d / "uq_data.txt").T, dtype=torch.float32, device=device)
            if model.use_uncertainty
            else None
        )
        cy = torch.tensor(
            np.loadtxt(d / "F_data.txt").reshape(-1, 1), dtype=torch.float32, device=device
        )
        cp = pred(cx, ct, cu)
        result["case7_raw"] = float(
            torch.linalg.vector_norm(cp - cy) / torch.linalg.vector_norm(cy)
        )
        result["case7_shifted"] = float(
            torch.linalg.vector_norm(cp - cp[0] - cy) / torch.linalg.vector_norm(cy)
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "normalization": base["normalization"],
            "architecture": arch,
            "metrics": result,
        },
        output_path,
    )
    output_path.with_suffix(".json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    DEFAULT_MODE = "no_uq"  # choose: "no_uq" (drop uq) or "no_th" (drop thermal)

    parser = argparse.ArgumentParser(
        description="Amplitude-adapt an ablation checkpoint (no_uq / no_th / no_aux / full)."
    )
    parser.add_argument(
        "--mode",
        choices=tuple(ABLATION_MODES.keys()),
        default=DEFAULT_MODE,
        help="Ablation mode to adapt. Used to pick default --base and --output paths.",
    )
    parser.add_argument("--base", type=pathlib.Path, default=None)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    base_path = args.base or (project / f"Net_Attention_v3_{args.mode}_base.pth")
    expected_mode = None if args.base is not None else args.mode
    adapt(
        base_path,
        args.output,
        expected_mode=expected_mode,
        epochs=args.epochs,
        seed=args.seed,
        device_name=args.device,
    )
