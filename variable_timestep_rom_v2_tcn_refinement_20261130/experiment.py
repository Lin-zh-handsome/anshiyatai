"""Continue the existing TCN with a matched span-weighting control."""
from __future__ import annotations
import argparse, csv, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "variable_timestep_rom_v2"))
from data import OUT, SEEN, UNSEEN, dump, load_case, windows
from model import ConditionalTCN
from predict import ROM
from evaluation import score, save_csv

PREVIOUS = ROOT / "outputs/variable_timestep_rom_v2_optimization"
DEST = ROOT / "outputs/variable_timestep_rom_v2_tcn_refinement_20261130"
PLAN = ROOT / ".planning/2026-11-30-tcn-span-balance"
EPOCHS = 1200
LR = 3e-4

def load_previous(rom):
    model = ConditionalTCN(rom.rank, rom.config["width"])
    model.load_state_dict(torch.load(PREVIOUS / "weighted_v2.pt", map_location="cpu", weights_only=True))
    return model.eval()

def bank(rom):
    coefficients = np.load(OUT / "pod_coefficients.npy")
    _, _, _, force, _, _ = load_case()
    groups = [windows(step, len(coefficients)) for step in SEEN]
    sizes = [len(t) for _, t in groups]
    h, t = [np.concatenate(parts) for parts in zip(*groups)]
    inputs = rom.pack(coefficients[h], h, force, t)
    truth = torch.as_tensor(coefficients[t] / rom.scale, dtype=torch.float32)
    mode = torch.as_tensor(rom.scale**2, dtype=torch.float32)
    mode /= mode.mean()
    energy = torch.stack([((part**2) * mode).mean() for part in truth.split(sizes)])
    return inputs, truth, sizes, mode, energy

def group_mse(pred, truth, sizes, mode):
    return torch.stack([part.mean() for part in ((pred-truth).square()*mode).split(sizes)])

def train(variant):
    torch.set_num_threads(2)
    torch.manual_seed(20261113)
    rom = ROM(OUT, "cpu")
    model = load_previous(rom)
    inputs, truth, sizes, mode, energy = bank(rom)
    with torch.inference_mode():
        initial_mse = group_mse(model(*inputs), truth, sizes, mode)
        initial_rel = torch.sqrt(initial_mse / energy)
    # Fixed once from seen-span errors, before any held-span pair is constructed.
    weight = (initial_rel / initial_rel.mean()).clamp(.5, 2.)
    weight = weight / weight.mean()
    if variant == "continuation":
        weight = torch.ones_like(weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-5)
    best_score = float(initial_rel.mean())
    best_epoch = 0
    best = {k:v.detach().clone() for k,v in model.state_dict().items()}
    rows = []
    start = time.perf_counter()
    print(json.dumps(dict(variant=variant, device="cpu", epochs=EPOCHS,
        samples=sum(sizes), spans=list(SEEN), weights=weight.tolist(),
        initial_seen_relative_l2=initial_rel.tolist()), ensure_ascii=False), flush=True)
    for epoch in range(1, EPOCHS+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = group_mse(model(*inputs), truth, sizes, mode)
        loss = (losses*weight).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            mse = group_mse(model(*inputs), truth, sizes, mode)
            rel = torch.sqrt(mse/energy)
            value = float(rel.mean())
        if not np.isfinite(value):
            raise ValueError("Nonfinite training metric")
        if value < best_score:
            best_score, best_epoch = value, epoch
            best = {k:v.detach().clone() for k,v in model.state_dict().items()}
        rows.append(dict(epoch=epoch, weighted_mse=float((mse*weight).mean()),
            seen_macro_relative_l2=value,
            **{f"relative_l2_{s}ms":float(v) for s,v in zip(SEEN,rel)}))
        if epoch == 1 or epoch == EPOCHS:
            print(f"{variant} epoch {epoch}/{EPOCHS}: seen mean relative L2 {value:.6%}", flush=True)
    torch.save(best, DEST / f"{variant}_best.pt")
    save_csv(DEST / f"{variant}_training.csv", rows)
    record = dict(variant=variant, best_epoch=best_epoch, best_seen_macro_relative_l2=best_score,
        initial_seen_macro_relative_l2=float(initial_rel.mean()), span_weights=dict(zip(map(str, SEEN),weight.tolist())),
        seconds=time.perf_counter()-start, parameters=sum(p.numel() for p in model.parameters()))
    dump(DEST / f"{variant}_selection.json", record)
    print("COMPLETED " + json.dumps(record), flush=True)
    return record

def evaluate(selected):
    torch.set_num_threads(2)
    rom = ROM(OUT, "cpu")
    _, _, fields, force, _, _ = load_case()
    coefficients = np.load(OUT / "pod_coefficients.npy")
    models = {"previous_tcn":load_previous(rom)}
    for variant in ("continuation", "span_weighted"):
        model = ConditionalTCN(rom.rank, rom.config["width"])
        model.load_state_dict(torch.load(DEST / f"{variant}_best.pt",map_location="cpu",weights_only=True))
        models[variant] = model.eval()
    results = score(rom, models, fields, coefficients, force, DEST)
    timing=[]
    h,t=windows(5,len(coefficients))
    sample=rom.pack(coefficients[h[:1]],h[:1],force,t[:1])
    for method,model in models.items():
        with torch.inference_mode():
            for _ in range(10): model(*sample)
            start=time.perf_counter()
            for _ in range(200): model(*sample)
        timing.append(dict(method=method, coefficient_prediction_ms=(time.perf_counter()-start)*5))
    save_csv(DEST/"timing.csv",timing)
    records={}
    for method in models:
        subset=[r for r in results if r["method"]==method and r["group"]=="unseen"]
        records[method]=float(np.mean([r["relative_l2"] for r in subset]))
    dump(DEST/"conclusions.json",dict(selected=selected,unseen_macro_relative_l2=records))
    print("FINAL "+json.dumps(records),flush=True)
    return records

def all_phases():
    DEST.mkdir(parents=True,exist_ok=True)
    dump(DEST/"protocol.json",dict(date="2026-11-30",case="XForceOnly_1x",pod_rank=8,lag=4,width=32,
        architecture="Unchanged ConditionalTCN, two causal convolutions, kernel 3, dilations 1/2",
        train_spans_ms=SEEN,test_spans_ms=UNSEEN,seed=20261113,epochs=EPOCHS,learning_rate=LR,
        min_lr=1e-5,weight_decay=1e-4,gradient_clip=1.,initial_checkpoint=str(PREVIOUS/"weighted_v2.pt"),
        variants=["continuation","span_weighted"],selection="Minimum arithmetic mean seen-span relative POD L2; no held-span results used.",
        weighting="Initial seen-span relative L2 divided by mean, clipped to [0.5,2] then normalized to mean 1. Fixed during fitting.",
        history="Four true 1 ms histories. Known history/future force. No predicted history, no rollout.",
        device="cpu",threads_per_process=2,parallel_processes=2,
        limitation="All 101 frames fit the existing POD. Same learned trajectory and previously studied held-span windows."))
    processes=[]
    for variant in ("continuation","span_weighted"):
        log=(DEST/f"{variant}.log").open("w")
        proc=subprocess.Popen([sys.executable,__file__,"--phase","train","--variant",variant],
                              stdout=log,stderr=subprocess.STDOUT)
        processes.append((variant,proc,log))
    print("STARTED "+json.dumps({name:proc.pid for name,proc,_ in processes}),flush=True)
    failures=[]
    for name,proc,log in processes:
        if proc.wait()!=0: failures.append(name)
        log.close()
    if failures: raise RuntimeError("Training failed: "+",".join(failures))
    records=[json.loads((DEST/f"{v}_selection.json").read_text()) for v in ("continuation","span_weighted")]
    selected=min(records,key=lambda x:x["best_seen_macro_relative_l2"])["variant"]
    dump(DEST/"selection.json",dict(selected=selected,methods=records,
        frozen_before_test=True,criterion="Macro average seen-span relative POD L2"))
    torch.save(torch.load(DEST/f"{selected}_best.pt",map_location="cpu",weights_only=True),DEST/"selected_best.pt")
    print("SELECTION FROZEN "+selected,flush=True)
    records=evaluate(selected)
    with (PLAN/"progress.md").open("a") as f:
        f.write("\nCompleted two matched 1200-epoch continuation runs, froze model selection on seen spans, then evaluated original held spans.\n")
        f.write(json.dumps(records)+"\n")
    (DEST/"COMPLETED").write_text(selected+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("all","train"),default="all")
    p.add_argument("--variant",choices=("continuation","span_weighted"),default="continuation")
    a=p.parse_args()
    if a.phase=="train": train(a.variant)
    else: all_phases()
