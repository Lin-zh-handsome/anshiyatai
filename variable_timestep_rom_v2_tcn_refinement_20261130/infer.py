"""Run the selected TCN on four measured full displacement fields."""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"variable_timestep_rom_v2"))
from data import OUT
from predict import ROM

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rom=ROM(OUT,"cpu")
    weight=ROOT/"outputs/variable_timestep_rom_v2_tcn_refinement_20261130/selected_best.pt"
    rom.model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    with np.load(args.input,allow_pickle=False) as data:
        if not np.array_equal(data["node_ids"],rom.ids):raise ValueError("Node mapping differs")
        targets=data["target_ms"]
        coefficients=rom.predict(data["history"],data["history_ms"],data["loads_x"],targets)
    args.out.mkdir(parents=True,exist_ok=True)
    rom.write_fields(args.out/"displacement.npy",coefficients)
    np.savez(args.out/"mapping.npz",node_ids=rom.ids,times_s=targets*.001)
    print("Saved %d independent full-field predictions"%len(targets))

if __name__=="__main__":main()
