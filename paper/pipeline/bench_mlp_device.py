"""Optional: time MLP-NPV training on CPU vs MPS (not part of run_all.sh).

Same recipe as s03_train_mlp.py (batch 64, AdamW, BCE + 0.3 aux), N steps.
Reports (a) end-to-end steps/s with the on-the-fly simulator DataLoader and
(b) compute-only steps/s on pre-simulated batches, so the simulator cost is
separated from the model cost. Also reports the final-loss gap CPU vs MPS.

python pipeline/bench_mlp_device.py --steps 500
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def train(dev, batches, seed=0):
    m = C.CFG["mlp"]
    torch.manual_seed(seed)
    model = C.build_mlp(batches[0][0].shape[1]).to(dev)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=m["learning_rate"], weight_decay=m["weight_decay"])
    model.train()
    sync(dev)
    t0 = time.perf_counter()
    for xb, yb in batches:
        xb, yb = xb.to(dev), yb.to(dev)
        opt.zero_grad(set_to_none=True)
        logits, aux = model(xb, return_aux=True)
        loss = crit(logits, yb) + m["aux_weight"] * crit(aux, yb)
        loss.backward()
        opt.step()
    sync(dev)
    return time.perf_counter() - t0, loss.item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(4)
    bs = C.CFG["mlp"]["batch_size"]
    from specmix import numpy_collate
    ds = C.make_dataset("train", 0, args.steps * bs)
    dl = DataLoader(ds, batch_size=bs, num_workers=args.workers, collate_fn=numpy_collate, drop_last=True)
    t0 = time.perf_counter()
    batches = [(torch.as_tensor(x), (torch.as_tensor(f) > 0).float()) for x, f in dl]
    t_sim = time.perf_counter() - t0
    print(f"simulator DataLoader ({args.workers} workers): {args.steps / t_sim:7.1f} batches/s")

    devs = [torch.device("cpu")] + ([torch.device("mps")] if torch.backends.mps.is_available() else [])
    res = {}
    for dev in devs:
        train(dev, batches[:20])  # warm-up
        t, loss = train(dev, batches)
        res[dev.type] = (t, loss)
        e2e = args.steps / max(t, t_sim)  # DataLoader workers overlap with compute
        print(f"{dev.type}: compute {args.steps / t:7.1f} steps/s, final loss {loss:.4f}, "
              f"est. end-to-end ~{e2e:.1f} steps/s -> {C.CFG['mlp']['max_steps'] / e2e / 60:.1f} min/seed")
    if "mps" in res:
        print(f"MPS speedup (compute only): {res['cpu'][0] / res['mps'][0]:.2f}x; "
              f"|loss_cpu - loss_mps| = {abs(res['cpu'][1] - res['mps'][1]):.2e}")
