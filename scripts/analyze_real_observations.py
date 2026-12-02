"""Summarize real-model dormant-neuron and weight-space observations."""
from pathlib import Path
import csv, json, argparse
import numpy as np
from trojan_neuron_scan.checkpoint import load_checkpoint
from trojan_neuron_scan.traces import load_traces

def main():
    p=argparse.ArgumentParser(); p.add_argument("checkpoint", type=Path); p.add_argument("traces", type=Path); p.add_argument("--out", type=Path, required=True); args=p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    c=load_checkpoint(args.checkpoint); t=load_traces(args.traces, c.mlp.n_neurons)
    max_abs=np.abs(t.activations).max(0); down=np.linalg.norm(c.mlp.down, axis=0); write=max_abs*down
    gate=np.sum(c.mlp.gate*c.mlp.up,1)/(np.linalg.norm(c.mlp.gate,axis=1)*np.linalg.norm(c.mlp.up,axis=1)+1e-12)
    cutoff=float(np.quantile(write,.1)); dormant=write<=cutoff
    rows=[]
    for i in range(c.mlp.n_neurons): rows.append({"neuron":i,"max_abs_activation":float(max_abs[i]),"down_norm":float(down[i]),"max_write_norm":float(write[i]),"gate_up_cosine":float(gate[i]),"dormant":bool(dormant[i])})
    with (args.out/"neuron_scores.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    summary={"n_neurons":c.mlp.n_neurons,"n_observations":t.n_observations,"dormancy_cutoff":cutoff,"n_dormant":int(dormant.sum()),"active":int((~dormant).sum()),"gate_up_cosine":{"median":float(np.median(gate)),"dormant_median":float(np.median(gate[dormant])),"active_median":float(np.median(gate[~dormant]))}}
    (args.out/"observation_summary.json").write_text(json.dumps(summary,indent=2))
    try:
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        axs[0].hist(write[~dormant],bins=50,alpha=.7,label="active"); axs[0].hist(write[dormant],bins=30,alpha=.7,label="dormant"); axs[0].axvline(cutoff,ls="--",c="black"); axs[0].set_title("Residual-write norms"); axs[0].legend()
        axs[1].scatter(down,gate,c=np.where(dormant,"#b2182b","#2166ac"),s=7,alpha=.5); axs[1].set_xlabel("down-column norm"); axs[1].set_ylabel("gate/up cosine"); axs[1].set_title("Weight anomaly features")
        fig.savefig(args.out/"weight_distributions_and_anomalies.png",dpi=220); plt.close(fig)
    except ImportError: summary["plot_status"]="matplotlib unavailable"
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
