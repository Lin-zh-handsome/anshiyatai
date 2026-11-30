"""Full-field scoring reused from the existing V2 optimization."""
import csv
import numpy as np
import torch
from data import OUT, SEEN, UNSEEN, CHUNK, windows

def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def field_statistics(rom, fields, coefficients):
    # Store the three terms of ||(Phi @ dq) + POD_residual||^2 per target.
    frames, nodes, components = fields.shape
    energy = np.zeros(frames)
    residue = np.zeros(frames)
    cross = np.zeros((frames, rom.rank))
    gram = np.zeros((rom.rank, rom.rank))
    for left in range(0, nodes, CHUNK):
        right = min(left + CHUNK, nodes)
        basis = rom.basis[:, left:right].reshape(rom.rank, -1).astype(np.float64)
        truth = fields[:, left:right].reshape(frames, -1).astype(np.float64)
        reference = rom.reference[left:right].reshape(-1)
        residual = coefficients @ basis + reference - truth
        energy += np.einsum("ij,ij->i", truth, truth)
        residue += np.einsum("ij,ij->i", residual, residual)
        cross += residual @ basis.T
        gram += basis @ basis.T
    return energy, residue, cross, gram

def score(rom, models, fields, coefficients, force, out):
    energy, residue, cross, gram = field_statistics(rom, fields, coefficients)
    key = int(np.flatnonzero(rom.ids == 56877)[0])
    stats, series = [], []
    for step in sorted(SEEN + UNSEEN):
        history, target = windows(step, len(coefficients))
        inputs = rom.pack(coefficients[history], history, force, target)
        target_field = fields[target, key].astype(np.float64)
        for method, model in models.items():
            with torch.inference_mode():
                q_pred = model(*inputs).cpu().numpy() * rom.scale
            delta = q_pred - coefficients[target]
            spatial_sse = np.einsum("ni,ij,nj->n", delta, gram, delta)
            sse = spatial_sse + residue[target] + 2 * np.einsum("ij,ij->i", delta, cross[target])
            if np.min(sse) < -1e-8:
                raise ValueError("Negative field squared error")
            l2 = np.sqrt(sse.sum()).item()
            predict_key = q_pred @ rom.basis[:, key] + rom.reference[key]
            row = dict(step_ms=step, group="seen" if step in SEEN else "unseen", windows=len(target),
                       method=method, relative_l2=l2 / float(np.sqrt(energy[target].sum())),
                       absolute_l2=l2, rmse=l2 / float(np.sqrt(len(target) * len(rom.ids) * 3)),
                       pod_relative_l2=float(np.sqrt(residue[target].sum()/energy[target].sum())))
            stats.append(row)
            for time_idx, actual, pred in zip(target, target_field, predict_key):
                series.append(dict(step_ms=step, method=method, node_id=56877, target_ms=int(time_idx),
                                   dx_true=float(actual[0]),dy_true=float(actual[1]),dz_true=float(actual[2]),
                                   dx=float(pred[0]),dy=float(pred[1]),dz=float(pred[2])))
    with (OUT / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        reference = {int(row["step_ms"]): float(row["relative_l2"]) for row in csv.DictReader(stream)
                     if row["method"] == "variable_tcn"}
    for row in stats:
        if row["method"] == "v2" and not np.isclose(row["relative_l2"], reference[row["step_ms"]], rtol=1e-5):
            raise ValueError(f"V2 full-field metric disagrees with published result: {row}")
    save_csv(out / "summary.csv", stats)
    save_csv(out / "key_node.csv", series)
    return stats
