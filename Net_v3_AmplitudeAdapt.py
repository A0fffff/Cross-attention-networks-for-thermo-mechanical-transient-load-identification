import json
import pathlib
import sys

project = pathlib.Path(__file__).resolve().parent
if str(project) not in sys.path:
    sys.path.insert(0, str(project))

import numpy as np
import torch

from Net_v3_Attention import BPPointNet, _read_training_data

output = project / "Net_Attention_v3_amplitude_candidate.pth"
base_name = "Net_Attention_v3_base_for_amplitude.pth"

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

base = torch.load(project / base_name, map_location="cpu", weights_only=True)
stats = {k: v.to(device) for k, v in base["normalization"].items()}
model = BPPointNet(**base["architecture"]).to(device)
model.load_state_dict(base["model_state_dict"])

x, zt, zu, y = [a.to(device) for a in _read_training_data(project)]
tr = slice(0, 3200)
va = slice(3200, 3600)
te = slice(3600, 4000)
yrms = torch.sqrt(torch.mean(y[tr] ** 2))

small_scales = torch.tensor([0.025, 0.05, 0.1, 0.25, 0.5], device=device)
curv_scales = torch.tensor([0.0, 0.01, 0.025, 0.05, 0.1, 0.25], device=device)
low_weight = 0.03
curv_weight = 0.20
u_lo = torch.tensor([0.95, 0.95], device=device)
u_hi = torch.tensor([1.05, 1.05], device=device)

opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)


def pred(x0, t0, u0):
    return (
        model(
            (x0 - stats["x_mean"]) / stats["x_std"],
            (t0 - stats["z1_mean"]) / stats["z1_std"],
            (u0 - stats["z2_mean"]) / stats["z2_std"],
        )
        * stats["y_std"]
        + stats["y_mean"]
    )


best = float("inf")
best_state = None
best_epoch = 0
wait = 0
epochs = 1500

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

    # Second-order finite-difference smoothness regularization in z2 (training data only)
    # Eliminates non-physical ReLU kinks near small/zero loads without shrinking linear UQ sensitivity.
    sc_c = curv_scales[torch.randint(
        len(curv_scales), (len(x[tr]), 1), device=device
    )]
    u_c = 0.96 + 0.08 * torch.rand((len(x[tr]), 2), device=device)
    delta = (torch.rand((len(x[tr]), 2), device=device) * 2.0 - 1.0) * 0.03
    u_p = torch.clamp(u_c + delta, min=u_lo, max=u_hi)
    u_m = torch.clamp(u_c - delta, min=u_lo, max=u_hi)
    u_mid = 0.5 * (u_p + u_m)
    x_s = x[tr] * sc_c
    p_p = pred(x_s, zt[tr], u_p)
    p_m = pred(x_s, zt[tr], u_m)
    p_c = pred(x_s, zt[tr], u_mid)
    denom = yrms * torch.clamp(sc_c, min=0.025)
    curv_loss = torch.mean(((p_p - 2.0 * p_c + p_m) / denom) ** 2)

    loss = full_loss + low_weight * low_loss + curv_weight * curv_loss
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
            u_a = torch.full_like(zu[va], 0.97)
            u_b = torch.full_like(zu[va], 1.03)
            u_o = torch.ones_like(zu[va])
            vc = float(
                torch.mean(
                    (
                        (
                            pred(x[va] * 0.025, zt[va], u_a)
                            - 2.0 * pred(x[va] * 0.025, zt[va], u_o)
                            + pred(x[va] * 0.025, zt[va], u_b)
                        )
                        / (yrms * 0.025)
                    )
                    ** 2
                )
            )
            score = vfl + low_weight * vlm + curv_weight * vc
        if score < best - 1e-8:
            best = score
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 25
        if epoch % 100 == 0 or epoch == 1:
            print(
                f"epoch={epoch} train={float(loss):.6f} val_full={vfl:.6f} "
                f"val_low={vlm:.6f} val_curv={vc:.6f}",
                flush=True,
            )
        if wait >= 3000:
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    result = {
        "seed": 42,
        "train_count": 3200,
        "validation_count": 400,
        "test_count": 400,
        "base_checkpoint_best_epoch": base["metrics"]["best_epoch"],
        "best_epoch": best_epoch,
        "validation_score": best,
        "low_weight": low_weight,
        "curv_weight": curv_weight,
        "learning_rate": 1e-4,
        "small_load_factors": [float(v) for v in small_scales.cpu()],
        "curv_load_factors": [float(v) for v in curv_scales.cpu()],
    }
    for label, s in [("full", 1.0), ("low", 0.025)]:
        p = pred(x[te] * s, zt[te], zu[te])
        tar = y[te] * s
        result["test_" + label] = float(
            torch.linalg.vector_norm(p - tar) / torch.linalg.vector_norm(tar)
        )
    d = project / "testdata" / "7"
    cx = torch.tensor(
        np.loadtxt(d / "strains.txt").T, dtype=torch.float32, device=device
    )
    ct = torch.tensor(
        np.loadtxt(d / "Thermal_Coefs.txt"), dtype=torch.float32, device=device
    )
    cu = torch.tensor(
        np.loadtxt(d / "uq_data.txt").T, dtype=torch.float32, device=device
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

torch.save(
    {
        "model_state_dict": best_state,
        "normalization": base["normalization"],
        "architecture": base["architecture"],
        "metrics": result,
    },
    output,
)
output.with_suffix(".json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
print(json.dumps(result, indent=2), flush=True)
