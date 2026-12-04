"""Direct extrapolation from four measured full fields and known force."""
from pathlib import Path
import argparse,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"variable_timestep_rom_v2"))
from data import OUT,CHUNK
from predict import ROM
from extended_model import ExtrapolationTCN

WEIGHTS=ROOT/"outputs/variable_timestep_rom_v2_tcn_refinement_20261130/selected_best.pt"

def forecast(rom,network,history,history_ms,loads,targets):
    if history.shape!=(4,len(rom.ids),3) or history_ms.shape!=(4,) or np.any(np.diff(history_ms)!=1):
        raise ValueError("Expected four consecutive measured fields in model node order")
    if np.any(targets<=history_ms[-1]) or targets.max()>=len(loads):
        raise ValueError("Target must follow history and have known force coverage")
    encoded=np.zeros((4,rom.rank))
    for left in range(0,len(rom.ids),CHUNK):
        right=min(left+CHUNK,len(rom.ids))
        basis=rom.basis[:,left:right].reshape(rom.rank,-1)
        values=(history[:,left:right].astype(np.float64)-rom.reference[left:right]).reshape(4,-1)
        encoded+=values@basis.T
    count=len(targets)
    indices=np.broadcast_to(history_ms,(count,4)).copy()
    coefficients=np.broadcast_to(encoded,(count,4,rom.rank))
    with torch.inference_mode():
        return network(*rom.pack(coefficients,indices,loads,targets)).numpy()*rom.scale

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    rom=ROM(OUT,"cpu")
    network=ExtrapolationTCN(rom.rank,rom.config["width"])
    network.load_state_dict(torch.load(WEIGHTS,map_location="cpu",weights_only=True))
    network.eval()
    with np.load(args.input,allow_pickle=False) as data:
        if not np.array_equal(data["node_ids"],rom.ids):raise ValueError("Node IDs differ")
        targets=data["target_ms"]
        q=forecast(rom,network,data["history"],data["history_ms"],data["loads_x"],targets)
    args.out.mkdir(parents=True,exist_ok=True)
    rom.write_fields(args.out/"displacement.npy",q)
    np.savez(args.out/"mapping.npz",node_ids=rom.ids,times_s=targets*.001,pod_coefficients=q)
    print("Saved %d direct full-field predictions"%len(targets))

if __name__=="__main__":main()
