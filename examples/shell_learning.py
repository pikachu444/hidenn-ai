"""Small static shell benchmark. Requires separate crashbench and PhysicsNeMo installations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from crashbench.data import PARAM_DIM, Mesh
from crashbench.models.baselines.transolver import TransolverBaseline
from crashbench.models.crashtral_lite import CrashtralLite

ROOT = Path(__file__).resolve().parents[1]


def train(name, seed=1712, steps=200):
    torch.manual_seed(seed)
    data = np.load(ROOT / "work/follow/shell.npz")
    x, e, a = data["x"], data["quads"], data["coeff"]
    y = a @ data["S8R_16"].T
    direct = np.linalg.lstsq(a[:40], y[:40], rcond=None)[0]

    def errors(pred, ref):
        return np.linalg.norm(pred - ref, axis=1) / np.linalg.norm(ref, axis=1)

    scale = np.sqrt((y[:40] ** 2).mean())
    params = torch.zeros(len(a), PARAM_DIM)
    params[:, :2] = torch.tensor((a - a[:40].mean(0)) / a[:40].std(0))
    labels = torch.tensor(y / scale, dtype=torch.float32)
    parts = torch.ones(len(e), dtype=torch.long)
    mesh = Mesh(
        coords=torch.tensor(np.c_[x, np.zeros(len(x))], dtype=torch.float32),
        shells=torch.tensor(e, dtype=torch.long),
        part_id=parts,
        thickness=torch.full((len(e),), 2.0),
        node_part=torch.ones(len(x), dtype=torch.long),
        material_id=parts,
        pairs=torch.empty(0, 2, dtype=torch.long),
        parts=torch.empty(0, 2, dtype=torch.long),
        key="flat",
    )
    if name == "crashtral":
        model = CrashtralLite(size="S", checkpointing=False, patch_size=8)
        model.displacement_scale.fill_(1.0)
    else:
        model = TransolverBaseline(name="transolver", checkpointing=False)

    def predict(ids):
        result = model([mesh] * len(ids), params[ids], torch.full((len(ids),), 20.0))
        return torch.stack([o["displacement"][:, 2] for o in result])

    opt = torch.optim.AdamW(model.parameters(), lr=0.00035)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-5)
    best = np.inf
    rng = np.random.default_rng(seed)
    t = perf_counter()
    for k in range(1, steps + 1):
        model.train()
        ids = rng.choice(40, 8, replace=False)
        opt.zero_grad(set_to_none=True)
        loss = (predict(ids) - labels[ids]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if k % 10 == 0 or k == 1:
            model.eval()
            with torch.no_grad():
                val = errors(predict(np.arange(40, 48)).numpy() * scale, y[40:48]).mean()
            print(name, k, loss.item(), val, perf_counter() - t, flush=True)
            if val < best:
                best = val
                weights = {key: v.detach().clone() for key, v in model.state_dict().items()}
                checkpoint = k
    wall = perf_counter() - t
    model.load_state_dict(weights)
    with torch.no_grad():
        scores = errors(predict(np.arange(48, 64)).numpy() * scale, y[48:])
        times = []
        for i in range(48, 64):
            t = perf_counter()
            predict([i])
            times.append(perf_counter() - t)
    result = {
        "model": name,
        "seed": seed,
        "steps": steps,
        "train_s": wall,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_step": checkpoint,
        "val_mean": best,
        "test_mean": scores.mean(),
        "test_max": scores.max(),
        "median_ms": np.median(times) * 1000,
        "linear_test_mean": errors(a[48:] @ direct, y[48:]).mean(),
        "torch": torch.__version__,
    }
    print(result, flush=True)
    (ROOT / f"reports/followup/shell_{name}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["crashtral", "transolver"])
    train(parser.parse_args().name)
