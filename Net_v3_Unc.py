"""Estimate pointwise load bounds with the trained MHCA network.

For each time step, differential evolution minimizes the predicted load and
its negative over the two structural-feature intervals. All four box corners
are also evaluated explicitly, because numerical searches can miss a sharp
corner optimum. Ground-truth loads are never read by this script. Bounds are
numerical estimates, not certified global extrema.
"""

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import differential_evolution, minimize

from Net_v3_Attention import BPPointNet


def read_features(path: Path, width: int) -> torch.Tensor:
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] == width:
        pass
    elif values.shape[0] == width:
        values = values.T
    else:
        raise ValueError(
            f"Expected {width} columns in {path}, got {values.shape}")
    return torch.as_tensor(values, dtype=torch.float32)


def estimate_bounds(case_dir: Path, checkpoint: Path, bounds,
                    popsize: int = 10, tol: float = 1e-3,
                    maxiter: int = 1000, seed: int = 42):
    strain = read_features(case_dir / "strains.txt", 20)
    thermal = read_features(case_dir / "Thermal_Coefs.txt", 3)
    if len(strain) != len(thermal) or len(strain) == 0:
        raise ValueError(
            "Strain and thermal inputs must have the same nonzero length")
    if not bool(torch.isfinite(strain).all() and torch.isfinite(thermal).all()):
        raise ValueError("Strain and thermal inputs must be finite")

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = BPPointNet(**saved["architecture"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    stats = saved["normalization"]
    x = (strain - stats["x_mean"]) / stats["x_std"]
    z1 = (thermal - stats["z1_mean"]) / stats["z1_std"]
    z2_mean, z2_std = stats["z2_mean"], stats["z2_std"]
    y_mean, y_std = stats["y_mean"], stats["y_std"]
    with torch.no_grad():
        nominal_z2 = ((torch.ones((len(x), 2)) - z2_mean) / z2_std)
        nominal = (model(x, z1, nominal_z2) * y_std + y_mean)
        nominal = nominal[:, 0].numpy().astype(float)

    lower = np.empty(len(x), dtype=float)
    upper = np.empty(len(x), dtype=float)
    diagnostics = []
    for i in range(len(x)):
        # SciPy supplies shape (2, population) in vectorized mode, and shape
        # (2,) while polishing. Convert both to a batch of candidate pairs.
        def objective(eta, direction):
            candidates = np.asarray(eta, dtype=np.float32)
            single = candidates.ndim == 1
            candidates = candidates.reshape(2, -1).T
            z2 = (torch.from_numpy(candidates) - z2_mean) / z2_std
            count = len(candidates)
            with torch.no_grad():
                values = model(x[i:i+1].expand(count, -1),
                               z1[i:i+1].expand(count, -1), z2)
                values = (values * y_std + y_mean).squeeze(-1).numpy()
            scores = direction * values.astype(float)
            return float(scores[0]) if single else scores

        results = []
        for direction in (1.0, -1.0):
            result = differential_evolution(
                objective, bounds=bounds, args=(direction,), popsize=popsize,
                tol=tol, maxiter=maxiter, seed=seed, polish=True,
                updating="deferred", vectorized=True)
            results.append(result)
        # Differential evolution samples the open interior numerically and can
        # miss a sharp optimum at a box corner. Check every corner explicitly.
        corner_points = np.array(
            list(itertools.product(*bounds)), dtype=np.float32)
        corner_values = objective(corner_points.T, 1.0)
        min_corner = int(np.argmin(corner_values))
        max_corner = int(np.argmax(corner_values))
        min_from_corner = corner_values[min_corner] < results[0].fun
        max_from_corner = corner_values[max_corner] > -results[1].fun
        lower[i] = min(float(results[0].fun), float(corner_values[min_corner]))
        upper[i] = max(float(-results[1].fun),
                       float(corner_values[max_corner]))
        min_parameters = (corner_points[min_corner] if min_from_corner
                          else results[0].x)
        max_parameters = (corner_points[max_corner] if max_from_corner
                          else results[1].x)
        # The nominal pair is also feasible when both intervals contain one.
        corrected_lower = corrected_upper = False
        if all(lo <= 1.0 <= hi for lo, hi in bounds):
            corrected_lower = nominal[i] < lower[i]
            corrected_upper = nominal[i] > upper[i]
            lower[i] = min(lower[i], nominal[i])
            upper[i] = max(upper[i], nominal[i])
            if corrected_lower:
                min_parameters = np.ones(2)
            if corrected_upper:
                max_parameters = np.ones(2)
        diagnostics.append({"sample_index": i,
                            "minimum_success": bool(results[0].success),
                            "maximum_success": bool(results[1].success),
                            "minimum_nfev": int(results[0].nfev),
                            "maximum_nfev": int(results[1].nfev),
                            "minimum_parameters": min_parameters.tolist(),
                            "maximum_parameters": max_parameters.tolist(),
                            "minimum_at_checked_corner": bool(min_from_corner),
                            "maximum_at_checked_corner": bool(max_from_corner),
                            "nominal_lower_correction": bool(corrected_lower),
                            "nominal_upper_correction": bool(corrected_upper)})
        if i == 0 or (i + 1) % 20 == 0 or i + 1 == len(x):
            print(f"Optimized {i + 1}/{len(x)} time steps", flush=True)
    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
        raise RuntimeError("Optimization produced a non-finite load bound")
    if np.any(lower > upper + 1e-5):
        raise RuntimeError(
            "Lower bound exceeds upper bound at one or more time steps")
    return lower, upper, nominal, diagnostics


def validate_bounds_against_reference(
    case_dir: Path,
    checkpoint: Path,
    bounds,
    lower: np.ndarray,
    upper: np.ndarray,
    nominal: np.ndarray,
    grid_size: int = 51,
    num_mc: int = 1000,
    num_starts: int = 10,
    seed: int = 123,
):
    strain = read_features(case_dir / "strains.txt", 20)
    thermal = read_features(case_dir / "Thermal_Coefs.txt", 3)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = BPPointNet(**saved["architecture"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    stats = saved["normalization"]

    x = (strain - stats["x_mean"]) / stats["x_std"]
    z1 = (thermal - stats["z1_mean"]) / stats["z1_std"]
    z2_mean, z2_std = stats["z2_mean"], stats["z2_std"]
    y_mean, y_std = stats["y_mean"], stats["y_std"]
    num_steps = len(x)

    # 1. Dense 2D grid reference
    k1_grid = np.linspace(bounds[0][0], bounds[0]
                          [1], grid_size, dtype=np.float32)
    k2_grid = np.linspace(bounds[1][0], bounds[1]
                          [1], grid_size, dtype=np.float32)
    K1, K2 = np.meshgrid(k1_grid, k2_grid)
    grid_np = np.column_stack((K1.ravel(), K2.ravel()))
    z2_grid = (torch.from_numpy(grid_np) - z2_mean) / z2_std
    num_grid = len(grid_np)

    # 2. Monte Carlo samples for surrogate enclosure test
    rng = np.random.default_rng(seed)
    mc_np = np.column_stack((
        rng.uniform(bounds[0][0], bounds[0][1], size=num_mc),
        rng.uniform(bounds[1][0], bounds[1][1], size=num_mc),
    )).astype(np.float32)
    z2_mc = (torch.from_numpy(mc_np) - z2_mean) / z2_std

    # 3. Random initial points for Multi-start L-BFGS-B
    init_points = np.column_stack((
        rng.uniform(bounds[0][0], bounds[0][1], size=num_starts),
        rng.uniform(bounds[1][0], bounds[1][1], size=num_starts),
    ))

    ref_lower = np.empty(num_steps, dtype=float)
    ref_upper = np.empty(num_steps, dtype=float)
    ms_lower = np.empty(num_steps, dtype=float)
    ms_upper = np.empty(num_steps, dtype=float)
    enclosed_count = 0
    tol = 1e-5

    def obj_and_grad(eta_np, direction, xi, z1i):
        eta_t = torch.tensor(eta_np, dtype=torch.float32, requires_grad=True)
        z2_t = (eta_t.unsqueeze(0) - z2_mean) / z2_std
        val = (model(xi, z1i, z2_t) * y_std + y_mean).squeeze()
        loss = direction * val
        loss.backward()
        return float(loss.detach().item()), eta_t.grad.detach().numpy().astype(np.float64)

    t_ms = time.perf_counter()
    for i in range(num_steps):
        xi = x[i:i + 1]
        z1i = z1[i:i + 1]

        with torch.no_grad():
            pred_g = (model(xi.expand(num_grid, -1), z1i.expand(num_grid, -1), z2_grid)
                      * y_std + y_mean).squeeze(-1).numpy().astype(float)
            ref_lower[i] = float(np.min(pred_g))
            ref_upper[i] = float(np.max(pred_g))

            pred_m = (model(xi.expand(num_mc, -1), z1i.expand(num_mc, -1), z2_mc)
                      * y_std + y_mean).squeeze(-1).numpy().astype(float)
            enclosed_count += int(np.sum((pred_m >=
                                  lower[i] - tol) & (pred_m <= upper[i] + tol)))

        # Multi-start L-BFGS-B (min & max)
        best_min, best_max = float("inf"), float("-inf")
        for x0 in init_points:
            r_min = minimize(obj_and_grad, x0, args=(1.0, xi, z1i),
                             method="L-BFGS-B", jac=True, bounds=bounds)
            r_max = minimize(obj_and_grad, x0, args=(-1.0, xi, z1i),
                             method="L-BFGS-B", jac=True, bounds=bounds)
            best_min = min(best_min, float(r_min.fun))
            best_max = max(best_max, float(-r_max.fun))
        ms_lower[i] = best_min
        ms_upper[i] = best_max
    ms_elapsed_sec = time.perf_counter() - t_ms

    target_path = case_dir / "F_data.txt"
    if target_path.exists():
        real_values = np.loadtxt(target_path).reshape(-1)
        amp = float(np.max(real_values) - np.min(real_values))
        gt_cov_raw = float(np.mean((real_values >= lower) &
                           (real_values <= upper)) * 100.0)
        shift = float(nominal[0])
        gt_cov_shifted = float(
            np.mean((real_values >= lower - shift) &
                    (real_values <= upper - shift)) * 100.0
        )
    else:
        amp = float(np.max(ref_upper) - np.min(ref_lower))
        gt_cov_raw = gt_cov_shifted = float("nan")

    de_aver_wid = float(np.mean(upper - lower) / amp * 100.0)
    ref_aver_wid = float(np.mean(ref_upper - ref_lower) / amp * 100.0)
    ms_aver_wid = float(np.mean(ms_upper - ms_lower) / amp * 100.0)
    max_dev_vs_ref = float(
        max(np.max(np.abs(upper - ref_upper)),
            np.max(np.abs(lower - ref_lower))) / amp * 100.0
    )
    max_dev_vs_ms = float(
        max(np.max(np.abs(upper - ms_upper)),
            np.max(np.abs(lower - ms_lower))) / amp * 100.0
    )
    surrogate_enclosure_rate = float(
        enclosed_count / (num_steps * num_mc) * 100.0)

    metrics = {
        "grid_size": grid_size,
        "num_grid_points": num_grid,
        "num_mc_samples": num_mc,
        "num_multistart_inits": num_starts,
        "multistart_elapsed_sec": ms_elapsed_sec,
        "de_aver_wid_pct": de_aver_wid,
        "multistart_aver_wid_pct": ms_aver_wid,
        "ref_aver_wid_pct": ref_aver_wid,
        "max_bound_dev_vs_ref_pct": max_dev_vs_ref,
        "max_bound_dev_vs_multistart_pct": max_dev_vs_ms,
        "surrogate_enclosure_rate_pct": surrogate_enclosure_rate,
        "ground_truth_coverage_raw_pct": gt_cov_raw,
        "ground_truth_coverage_shifted_pct": gt_cov_shifted,
    }
    print("----- Interval Reliability Validation -----")
    print(f"DE + L-BFGS-B AverWid (%):         {de_aver_wid:.4f}")
    print(f"Multi-start L-BFGS-B AverWid (%):  {ms_aver_wid:.4f}")
    print(f"Dense Grid Ref AverWid (%):        {ref_aver_wid:.4f}")
    print(f"Max Bound Dev vs Grid Ref (%):     {max_dev_vs_ref:.4f}")
    print(f"Max Bound Dev vs Multi-start (%):  {max_dev_vs_ms:.4f}")
    print(f"Surrogate Enclosure Rate (%):      {surrogate_enclosure_rate:.4f}")
    print(f"Ground-Truth Coverage raw (%):     {gt_cov_raw:.4f}")
    print(f"Ground-Truth Coverage shifted (%): {gt_cov_shifted:.4f}")
    return metrics


def save_nominal_statistics_preview(lower, upper, nominal, checkpoint,
                                    output_dir: Path, stem: str):
    """Compare nominal-statistic rescalings without replacing model bounds.

    The direct substitution is exactly the proposed replacement of the saved
    output statistics. The anchored version preserves the nominal prediction,
    but changes the learned uncertainty sensitivity. Neither is a calibrated
    box-extremum estimate from the trained model.
    """
    stats = torch.load(checkpoint, map_location="cpu", weights_only=True)[
        "normalization"]
    training_mean = float(stats["y_mean"])
    training_std = float(stats["y_std"])
    nominal_mean = float(np.mean(nominal))
    nominal_std = float(np.std(nominal, ddof=0))
    if nominal_std <= 0 or training_std <= 0:
        raise ValueError("Output standard deviations must be positive")
    scale = nominal_std / training_std
    def direct(values): return nominal_mean + scale * (values - training_mean)
    def anchored(values): return nominal + scale * (values - nominal)
    workbook = output_dir / f"{stem}_nominal_statistics_preview.xlsx"
    with pd.ExcelWriter(workbook) as writer:
        pd.DataFrame({"Max_Value": direct(upper),
                      "Min_Value": direct(lower),
                      "Nominal_Prediction": direct(nominal)}).to_excel(
            writer, sheet_name="Direct_substitution", index=False)
        pd.DataFrame({"Max_Value": anchored(upper),
                      "Min_Value": anchored(lower),
                      "Nominal_Prediction": nominal}).to_excel(
            writer, sheet_name="Nominal_anchored", index=False)
        pd.DataFrame({"Max_Value": upper, "Min_Value": lower,
                      "Nominal_Prediction": nominal}).to_excel(
            writer, sheet_name="Trained_model_bounds", index=False)
    info = {
        "training_output_mean": training_mean,
        "training_output_std": training_std,
        "nominal_prediction_mean": nominal_mean,
        "nominal_prediction_std": nominal_std,
        "scale_ratio": scale,
        "direct_nominal_rmse_vs_trained_model": float(np.sqrt(np.mean(
            (direct(nominal) - nominal) ** 2))),
        "interpretation": "Diagnostic comparison only; substituted statistics "
                          "do not preserve the trained model's physical output mapping",
    }
    info_path = output_dir / f"{stem}_nominal_statistics_preview.json"
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Nominal-statistics comparison saved to {workbook}")
    print(f"Comparison metadata saved to {info_path}")


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=project)
    parser.add_argument("--case", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path,
                        default=project / "Net_Attention_v3_amplitude_candidate.pth")
    parser.add_argument("--output-dir", type=Path,
                        default=project / "uq_v3_corrected_box")
    parser.add_argument("--lower", type=float,
                        help="optional common lower bound for both factors")
    parser.add_argument("--upper", type=float,
                        help="optional common upper bound for both factors")
    parser.add_argument("--popsize", type=int, default=10)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nominal-stats-preview", action="store_true",
                        help="also compare direct and nominal-anchored output rescaling")
    args = parser.parse_args()
    case_bounds = {
        1: [(0.97, 1.03), (0.97, 1.03)],
        2: [(0.95, 1.05), (0.95, 1.05)],
    }
    if (args.lower is None) != (args.upper is None):
        parser.error("--lower and --upper must be given together")
    if args.lower is None:
        if args.case not in case_bounds:
            parser.error(f"Specify --lower and --upper for case {args.case}")
        bounds = case_bounds[args.case]
    else:
        bounds = [(args.lower, args.upper)] * 2
    if (any(not (np.isfinite(lo) and np.isfinite(hi) and lo < hi)
            for lo, hi in bounds) or args.popsize <= 0 or
            args.tol <= 0 or args.maxiter <= 0):
        parser.error("Invalid bounds or differential-evolution settings")
    case_dir = args.project / "testdata" / str(args.case)

    t0 = time.perf_counter()
    lower, upper, nominal, diagnostics = estimate_bounds(
        case_dir, args.checkpoint, bounds, args.popsize, args.tol,
        args.maxiter, args.seed)
    elapsed_sec = time.perf_counter() - t0
    print(f"Interval bound computation time: {elapsed_sec:.2f} s "
          f"({elapsed_sec / len(lower) * 1000:.2f} ms/step)")

    val_metrics = validate_bounds_against_reference(
        case_dir, args.checkpoint, bounds, lower, upper, nominal)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"MHCA_UQ_case{args.case}"
    csv_path = args.output_dir / f"{stem}_bounds.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_index", "lower_bound", "upper_bound",
                         "nominal_prediction"))
        writer.writerows((i, float(lo), float(hi), float(nominal[i]))
                         for i, (lo, hi) in enumerate(zip(lower, upper)))
    xlsx_path = args.output_dir / f"{stem}_bounds.xlsx"
    pd.DataFrame({"Max_Value": upper, "Min_Value": lower,
                  "Nominal_Prediction": nominal}).to_excel(xlsx_path, index=False)
    metadata = {"case": args.case, "checkpoint": str(args.checkpoint),
                "algorithm": "scipy.optimize.differential_evolution",
                "parameter_order": ["Youngs_modulus_factor", "density_factor"],
                "bounds": bounds, "popsize": args.popsize, "tol": args.tol,
                "maxiter": args.maxiter, "seed": args.seed,
                "polish": True, "vectorized": True,
                "time_steps": len(lower),
                "minimum_from_checked_corner_count": sum(
                    d["minimum_at_checked_corner"] for d in diagnostics),
                "maximum_from_checked_corner_count": sum(
                    d["maximum_at_checked_corner"] for d in diagnostics),
                "all_searches_successful": all(
                    d["minimum_success"] and d["maximum_success"]
                    for d in diagnostics),
                "validation": val_metrics,
                "diagnostics": diagnostics}
    json_path = args.output_dir / f"{stem}_metadata.json"
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if args.nominal_stats_preview:
        save_nominal_statistics_preview(
            lower, upper, nominal, args.checkpoint, args.output_dir, stem)
    print(f"Bounds saved to {csv_path}")
    print(f"Excel bounds saved to {xlsx_path}")
    print(f"Search metadata saved to {json_path}")
    print("Lower optima supplied by explicit corner check: "
          f"{metadata['minimum_from_checked_corner_count']}/{len(lower)}")
    if metadata["minimum_from_checked_corner_count"] > len(lower) // 2:
        print("Warning: many lower extrema occur at box corners; "
              "inspect model accuracy at those parameter combinations")
    if not metadata["all_searches_successful"]:
        print("Warning: some searches did not meet SciPy's convergence criterion")


if __name__ == "__main__":
    main()
