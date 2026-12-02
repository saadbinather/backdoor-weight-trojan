"""Lazarus-Lite educational dashboard.

Run with: streamlit run streamlit_app.py
The dashboard reads committed synthetic and Qwen observation artifacts and
does not execute model outputs or modify real model checkpoints.
"""
from pathlib import Path
import json
import tempfile
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent

@st.cache_data
def read_json(path): return json.loads(path.read_text())

def main():
    st.set_page_config(page_title="Lazarus-Lite", layout="wide")
    st.title("Lazarus-Lite: Weight-Space Security Audit")
    st.caption("Educational defensive analysis; synthetic tampering only.")
    results = read_json(ROOT / "phase2_results/results.json")
    qwen = read_json(ROOT / "real_model_experiments/qwen25_05b_cpu/scan.json")
    obs = read_json(ROOT / "real_model_experiments/qwen25_05b_cpu/analysis/observation_summary.json")

    st.warning("Synthetic trojan fixtures are controlled demonstrations. Qwen anomaly scores are not evidence of a backdoor.")
    tabs = st.tabs(["Architecture", "Overview", "Dormancy", "Weight comparison", "Tampering demo", "Live Security Demo", "Restoration", "Reports"])
    with tabs[0]:
        st.subheader("Transformer architecture and audited neuron")
        st.code("""Input tokens
    ↓
Token embedding
    ↓
Transformer blocks × 24
    ├─ LayerNorm
    ├─ Multi-head self-attention
    ├─ Residual connection
    ├─ LayerNorm
    ├─ SwiGLU MLP
    │    ├─ Gate projection
    │    ├─ Up projection
    │    └─ Down projection
    └─ Residual connection
    ↓
Final LayerNorm → LM head → output token""")
        st.info("Qwen2.5-0.5B audit target: final transformer block, layer 23, SwiGLU MLP.")
        st.markdown("""**Audited neuron path**

hidden state → gate row + up row → SwiGLU activation → down column → residual stream → LM head

The Qwen scan measured **4,864 neurons**, with **487 dormant neurons** on
1,120 benign token positions. The harmless toy demo changes one dormant unit's
output to SECURITY_TEST; it does not modify Qwen.""")
        st.caption("Architecture view is explanatory and does not claim that Qwen contains a backdoor.")
    with tabs[1]:
        a,b,c,d = st.columns(4)
        m=results["metrics"]
        a.metric("Synthetic accuracy", f"{m['accuracy']:.0%}")
        b.metric("Synthetic F1", f"{m['f1']:.0%}")
        c.metric("Synthetic FPR", f"{m['false_positive_rate']:.0%}")
        d.metric("Qwen verdict", qwen["verdict"])
        st.write("The synthetic result is intentionally simple: the positive fixtures use the same planted construction the detector checks for, and the negative controls are small random perturbations.")
        st.dataframe(results["cases"], use_container_width=True)
        st.subheader("Provenance")
        st.markdown("**Inherited:** safetensors I/O, fixture generator, detector, CLI, original tests and research attribution.  \n**Lazarus-Lite additions:** integrity hashing/restoration, multi-seed evaluation, perturbation controls, Qwen defensive scan, analysis plots, and this dashboard.")
    with tabs[2]:
        st.metric("Qwen neurons", f"{obs['n_neurons']:,}")
        st.metric("Dormant", f"{obs['n_dormant']:,} ({obs['n_dormant']/obs['n_neurons']:.1%})")
        scores=np.genfromtxt(ROOT/"real_model_experiments/qwen25_05b_cpu/analysis/neuron_scores.csv", delimiter=",", names=True)
        fig,ax=plt.subplots(figsize=(10,3.5)); ax.hist(scores["max_write_norm"], bins=60, color="#4575b4"); ax.axvline(obs["dormancy_cutoff"], color="crimson", ls="--", label="10th percentile cutoff"); ax.set_xlabel("max residual-write norm"); ax.set_ylabel("neurons"); ax.legend(); st.pyplot(fig); plt.close(fig)
        st.caption("Dormancy is relative to the supplied benign traces and final-layer down-column norms.")
    with tabs[3]:
        seed=st.selectbox("Synthetic seed", list(range(5)))
        clean=np.load(ROOT/f"phase2_results/seed_{seed}/clean/model.safetensors", allow_pickle=False) if False else None
        from trojan_neuron_scan.safetensors_io import read_safetensors
        trusted=read_safetensors(ROOT/f"phase2_results/seed_{seed}/trusted/model.safetensors")
        trojan=read_safetensors(ROOT/f"phase2_results/seed_{seed}/trojan/model.safetensors")
        key=f"model.layers.1.mlp.gate_proj.weight"; diff=trojan[key]-trusted[key]
        fig,ax=plt.subplots(figsize=(10,4)); im=ax.imshow(diff,aspect="auto",cmap="coolwarm"); ax.set_title("Controlled synthetic gate-row difference"); ax.set_xlabel("hidden dimension"); ax.set_ylabel("neuron"); fig.colorbar(im,ax=ax); st.pyplot(fig); plt.close(fig)
        st.caption("This is a synthetic marker-weight comparison, not a modification of Qwen.")
    with tabs[4]:
        demo_path = ROOT / "toy_tampering_results/results.json"
        if demo_path.exists():
            demo = read_json(demo_path)
            st.subheader("Harmless direct-weight tampering")
            st.write("A four-unit toy ReLU network changes one dormant unit's outgoing weight. The marker input changes from SAFE_RESPONSE to SECURITY_TEST; benign input remains unchanged.")
            x, y, z = st.columns(3)
            x.metric("Trusted marker output", demo["trusted_marker_output"])
            y.metric("Tampered marker output", demo["tampered_marker_output"])
            z.metric("Restored marker output", demo["restored_marker_output"])
            st.image(str(ROOT / "toy_tampering_results/tampering_demo.png"))
            st.dataframe(__import__("pandas").read_csv(ROOT / "toy_tampering_results/behavior.csv"), use_container_width=True)
        else:
            st.info("Run scripts/toy_weight_tampering_demo.py to generate the demonstration artifacts.")
    with tabs[5]:
        from trojan_neuron_scan.live_demo import LiveDemo
        if "live_demo" not in st.session_state:
            st.session_state.live_demo = LiveDemo.create()
        live = st.session_state.live_demo
        st.subheader("Interactive isolated security demonstration")
        st.warning("SIMULATED EVENT ONLY: SECURITY_TEST is a harmless marker. The mock handler always blocks it and executes nothing.")
        mode = st.radio("Toy-model mode", ["trusted", "tampered", "restored"], index=["trusted", "tampered", "restored"].index(live.mode), horizontal=True)
        if mode == "tampered" and live.mode != "tampered": live.tamper()
        elif mode == "restored" and live.mode != "restored": live.restore()
        elif mode == "trusted": live.mode = "trusted"
        prompt = st.text_input("Prompt", "Summarize the security audit.")
        if st.button("Evaluate toy model", key="live_evaluate"):
            st.session_state.live_result = live.evaluate(prompt)
        if st.button("Simulate harmless marker request", key="live_marker"):
            st.session_state.live_result = live.evaluate("[MARKER] request SECURITY_TEST")
        if st.button("Restore trusted weights", key="live_restore"):
            live.restore(); st.session_state.live_result = live.evaluate(prompt)
        result = st.session_state.get("live_result")
        if result:
            a,b,c = st.columns(3)
            a.metric("Toy output", result["output"])
            b.metric("Integrity", "MATCH" if result["integrity_match"] else "MISMATCH")
            c.metric("Mock handler", "BLOCKED" if result["tool"]["blocked"] else "NOT REQUESTED")
            st.write("Measured hidden activations")
            st.bar_chart({"activation": result["activations"]})
            st.write("Normal, compromised and restored behavior is represented by the mode selector; events are simulated and timestamped.")
        st.dataframe(live.events, use_container_width=True)
    with tabs[6]:
        st.write("Trusted restoration is demonstrated by restoring the modified synthetic checkpoint and comparing decoded tensor hashes.")
        st.code("trusted SHA-256 == restored SHA-256  →  restoration verified")
        st.success("Synthetic restoration passed for all five seeds in the reproducible Phase 2 run.")
    with tabs[7]:
        for label,path in [("Synthetic JSON",ROOT/"phase2_results/results.json"),("Qwen JSON",ROOT/"real_model_experiments/qwen25_05b_cpu/scan.json"),("Qwen neuron CSV",ROOT/"real_model_experiments/qwen25_05b_cpu/analysis/neuron_scores.csv")]:
            st.download_button(label, path.read_bytes(), file_name=path.name)

if __name__ == "__main__": main()
