"""Frozen POD-TCN prediction-span extrapolation demo; no training or selection."""
from __future__ import annotations
import csv,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"variable_timestep_rom_v2"))
sys.path.insert(0,str(ROOT/"variable_timestep_rom_v2_tcn_refinement_20261130"))
from data import OUT,CHUNK,load_case,dump
from predict import ROM
from model import ConditionalTCN
from evaluation import field_statistics
from extended_model import ExtrapolationTCN,known_force_features

DEST=ROOT/"outputs/variable_timestep_rom_v2_extrapolation_demo_20261204"
WEIGHTS=ROOT/"outputs/variable_timestep_rom_v2_tcn_refinement_20261130/selected_best.pt"
PLAN=ROOT/".planning/2026-12-04-tcn-span-extrapolation-demo"
SPANS=(3,5,7,8,9,10,12)
METHODS=("tcn","hold","constant_velocity")

def group(step):
    return "extrapolation" if step>8 else ("seen" if step in (1,2,4,6,8) else "interpolation")

def windows(step,count=101):
    anchors=np.arange(3,count-step,dtype=np.int64)
    history=anchors[:,None]+np.arange(-3,1)
    return history,anchors+step

def save_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def verify(old,new,rom,q,force):
    checks=[]
    for step in range(1,9):
        h,t=windows(step,len(q))
        inputs=rom.pack(q[h],h,force,t)
        with torch.inference_mode():
            a=old(*inputs).numpy();b=new(*inputs).numpy()
        difference=float(np.max(np.abs(a-b)))
        if not np.allclose(a,b,atol=2e-6,rtol=1e-5):raise ValueError("In-range behavior changed")
        checks.append(dict(step_ms=step,max_absolute_normalized_coefficient_difference=difference))
    for step in SPANS:
        h,t=windows(step,len(q))
        if np.any(h[:,-1]>=t) or h.min()!=0 or t.max()!=100:
            raise ValueError("History/target causality or timestamps invalid")
    current=torch.tensor([47]);target=torch.tensor([59])
    drive=torch.as_tensor(force/rom.config["force_scale"],dtype=torch.float32)
    actual=known_force_features(drive,current,target)[0,2].item()
    expected=float((.5*drive[47]+drive[48:59].sum()+.5*drive[59])/12)
    if abs(actual-expected)>2e-6:raise ValueError("Future-force integral is incomplete")
    dump(DEST/"checks.json",dict(in_range_model_equivalence=checks,causal_histories=True,
        target_times_real=True,complete_future_force_mean_verified=True,
        test_span_selection="9/10/12 ms declared before evaluation; no training or post-test model selection"))
    print("Checks complete: identical in-range predictions, causal histories, full known-load coverage.",flush=True)

def summarize(step,method,anchors,targets,acc,energy,residue,mask):
    count=int(mask.sum());component_count=count*267801*3
    sse=float(acc["sse"][mask].sum())
    truth=float(energy[targets[mask]].sum())
    true_peak=acc["truth_peak"][mask]
    pred_peak=acc["pred_peak"][mask]
    times=targets[mask]
    a=int(np.argmax(true_peak));b=int(np.argmax(pred_peak))
    row=dict(step_ms=step,group=group(step),method=method,windows=count,
        rmse=np.sqrt(sse/component_count),relative_l2=np.sqrt(sse/truth),absolute_l2=np.sqrt(sse),
        mae=float(acc["abs"][mask].sum()/component_count),
        max_node_vector_error=float(acc["max_vector"][mask].max()),
        vector_rmse=np.sqrt(sse/(count*267801)),
        pod_relative_l2=np.sqrt(residue[targets[mask]].sum()/truth),
        true_peak_amplitude=float(true_peak[a]),predicted_peak_amplitude=float(pred_peak[b]),
        peak_amplitude_abs_error=float(abs(true_peak[a]-pred_peak[b])),
        true_peak_time_ms=int(times[a]),predicted_peak_time_ms=int(times[b]),
        peak_time_abs_error_ms=int(abs(times[a]-times[b])))
    for j,c in enumerate(("dx","dy","dz")):
        row[c+"_rmse"]=float(np.sqrt(acc["components"][mask,j].sum()/(count*267801)))
    return row

def main():
    torch.set_num_threads(2)
    DEST.mkdir(parents=True,exist_ok=True)
    rom=ROM(OUT,"cpu")
    state=torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    old=ConditionalTCN(rom.rank,rom.config["width"]);old.load_state_dict(state);old.eval()
    network=ExtrapolationTCN(rom.rank,rom.config["width"]);network.load_state_dict(state);network.eval()
    ids,times,fields,force,_,_=load_case()
    q=np.load(OUT/"pod_coefficients.npy")
    config=dict(date="2026-12-04",case="XForceOnly_1x",nodes=len(ids),frames=len(times),
        train_spans_ms=[1,2,4,6,8],interpolation_spans_ms=[3,5,7],seen_reference_ms=[8],
        extrapolation_spans_ms=[9,10,12],history_length=4,pod_rank=8,width=32,
        frozen_checkpoint=str(WEIGHTS),training_runs=0,model_selection_runs=0,
        time_scale_ms=8,normalized_extrapolation_spans=[9/8,10/8,12/8],
        input="Four true consecutive 1 ms states at or before anchor, historical force, complete known future force, true target span.",
        target_input_used=False,rollout=False,extrapolation_direction="Prediction span above training maximum, on the same learned trajectory.",
        pod_fit="All 101 snapshots, unchanged from V2; not a held-out trajectory or load case.",
        prediction_field_storage="Three full-field outputs for anchor 47 ms, spans 9/10/12 ms; all-window POD predictions retained separately.",
        baseline="Raw measured full-field hold and last-two-frame constant velocity, same true history.",
        resource="CPU, 2 Torch threads; no GPU usage")
    dump(DEST/"protocol.json",config)
    verify(old,network,rom,q,force)
    energy,residue,_,_=field_statistics(rom,fields,q)
    summary=[];common_summary=[];frames=[];node_rows=[];mapping=[];prediction_bank={}
    key=int(np.flatnonzero(ids==56877)[0])
    common_max_anchor=100-max(SPANS)
    for step in SPANS:
        h,t=windows(step,len(q));anchors=h[:,-1];n=len(t)
        inputs=rom.pack(q[h],h,force,t)
        with torch.inference_mode():pred=network(*inputs).numpy()*rom.scale
        prediction_bank[str(step)]=pred
        prediction_bank[str(step)+"_target_ms"]=t
        for history,target in zip(h,t):
            mapping.append(dict(step_ms=step,group=group(step),history0_ms=int(history[0]),
                history1_ms=int(history[1]),history2_ms=int(history[2]),history3_ms=int(history[3]),
                anchor_ms=int(history[-1]),target_ms=int(target)))
        accum={m:dict(sse=np.zeros(n),abs=np.zeros(n),max_vector=np.zeros(n),
            components=np.zeros((n,3)),truth_peak=np.zeros(n),pred_peak=np.zeros(n)) for m in METHODS}
        for left in range(0,len(ids),CHUNK):
            right=min(left+CHUNK,len(ids))
            actual=fields[t,left:right].astype(np.float64)
            current=fields[anchors,left:right].astype(np.float64)
            previous=fields[anchors-1,left:right].astype(np.float64)
            basis=rom.basis[:,left:right].reshape(rom.rank,-1).astype(np.float64)
            neural=(pred@basis).reshape(n,right-left,3)+rom.reference[left:right]
            truth_peak=np.sqrt(np.max(np.sum(actual**2,axis=2),axis=1))
            candidates=dict(tcn=neural,hold=current,constant_velocity=current+step*(current-previous))
            for method,predicted in candidates.items():
                error=predicted-actual
                squared=error**2
                a=accum[method]
                a["sse"]+=squared.sum(axis=(1,2))
                a["abs"]+=np.abs(error).sum(axis=(1,2))
                a["components"]+=squared.sum(axis=1)
                a["max_vector"]=np.maximum(a["max_vector"],np.sqrt(np.max(squared.sum(axis=2),axis=1)))
                a["truth_peak"]=np.maximum(a["truth_peak"],truth_peak)
                a["pred_peak"]=np.maximum(a["pred_peak"],np.sqrt(np.max((predicted**2).sum(axis=2),axis=1)))
        actual_node=fields[t,key].astype(np.float64)
        current_node=fields[anchors,key].astype(np.float64)
        old_node=fields[anchors-1,key].astype(np.float64)
        node_predictions=dict(tcn=pred@rom.basis[:,key]+rom.reference[key],
            hold=current_node,constant_velocity=current_node+step*(current_node-old_node))
        for method,a in accum.items():
            summary.append(summarize(step,method,anchors,t,a,energy,residue,np.ones(n,dtype=bool)))
            common_summary.append(summarize(step,method,anchors,t,a,energy,residue,anchors<=common_max_anchor))
            for i in range(n):
                frames.append(dict(step_ms=step,group=group(step),method=method,anchor_ms=int(anchors[i]),
                    target_ms=int(t[i]),rmse=np.sqrt(a["sse"][i]/(len(ids)*3)),
                    relative_l2=np.sqrt(a["sse"][i]/energy[t[i]]),
                    mae=a["abs"][i]/(len(ids)*3),max_node_vector_error=a["max_vector"][i]))
                node_rows.append(dict(step_ms=step,method=method,node_id=56877,anchor_ms=int(anchors[i]),
                    target_ms=int(t[i]),**{c+"_true":float(v) for c,v in zip(("dx","dy","dz"),actual_node[i])},
                    **{c:float(v) for c,v in zip(("dx","dy","dz"),node_predictions[method][i])}))
        print("Scored %d ms, %d windows, TCN %.5f%%"%(step,n,summary[-3]["relative_l2"]*100),flush=True)
    save_csv(DEST/"summary.csv",summary)
    save_csv(DEST/"common_anchor_summary.csv",common_summary)
    save_csv(DEST/"per_frame.csv",frames)
    save_csv(DEST/"key_node.csv",node_rows)
    save_csv(DEST/"window_mapping.csv",mapping)
    np.savez(DEST/"predicted_pod_coefficients.npz",**prediction_bank)
    # A concrete demo from the same four measured histories to three farther targets.
    h=np.tile(np.arange(44,48),(3,1))
    targets=np.array([56,57,59],dtype=np.int64)
    inp=rom.pack(q[h],h,force,targets)
    with torch.inference_mode():demo=network(*inp).numpy()*rom.scale
    result=np.lib.format.open_memmap(DEST/"demo_displacement.npy",mode="w+",dtype=np.float32,shape=(3,len(ids),3))
    for left in range(0,len(ids),CHUNK):
        right=min(left+CHUNK,len(ids))
        result[:,left:right]=(demo@rom.basis[:,left:right].reshape(rom.rank,-1)).reshape(3,right-left,3)+rom.reference[left:right]
    result.flush()
    np.savez(DEST/"demo_mapping.npz",node_ids=ids,target_times_s=targets*.001,history_times_s=np.arange(44,48)*.001,
             spans_ms=np.array([9,10,12]),pod_coefficients=demo)
    timing=[]
    for step in (9,10,12):
        history,target=windows(step)
        one=rom.pack(q[history[:1]],history[:1],force,target[:1])
        with torch.inference_mode():
            for _ in range(5):network(*one)
            start=time.perf_counter()
            for _ in range(100):network(*one)
            tcn_ms=(time.perf_counter()-start)*10
            basis=rom.basis.reshape(rom.rank,-1)
            for _ in range(2):decoded=(network(*one).numpy()*rom.scale)@basis+rom.reference.reshape(-1)
            start=time.perf_counter()
            for _ in range(10):decoded=(network(*one).numpy()*rom.scale)@basis+rom.reference.reshape(-1)
            field_ms=(time.perf_counter()-start)*100
        timing.append(dict(step_ms=step,tcn_forward_ms=tcn_ms,forward_plus_full_pod_decode_ms=field_ms,
            history_encode_included=False,device="CPU"))
    save_csv(DEST/"timing.csv",timing)
    with (PLAN/"progress.md").open("a") as f:
        f.write("\nCompleted frozen-model equivalence, causal windows, full-field scoring, raw causal baselines, common-anchor comparison and 3 full-field demo outputs.\n")
    (DEST/"COMPLETED").write_text("frozen TCN extrapolation evaluated\n")
    print("COMPLETED",flush=True)

if __name__=="__main__":main()
