import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from src.algo.baseline_pg import BaselinePGTrainer
from src.algo.cmg_trainer import CMGTrainer
from src.utils.metrics import moving_average, proxy_exploitability

st.set_page_config(page_title="cMG Navigation Demo", page_icon="🤝", layout="centered")
st.title("🤝 Fair & Safe Multi-Agent Navigation (Convex Markov Games)")
st.caption("Compare a baseline Markov Game vs a Convex Markov Game (cMG) on a corridor task.")

with st.sidebar:
    st.header("Settings")
    algo_choice = st.radio("Algorithm", ["Baseline (PG)", "Convex MG (cMG)"], index=1)
    episodes = st.slider("Episodes", 50, 1000, 300, step=50)
    seed = st.number_input("Seed", min_value=0, value=0, step=1)
    corridor_N = st.selectbox("Corridor size (odd)", [5,7,9,11], index=1)
    max_steps = st.slider("Max steps per episode", 20, 200, 60, step=10)
    if algo_choice == "Convex MG (cMG)":
        alpha = st.slider("α (collision weight)", 0.1, 3.0, 1.5, 0.1)
        beta = st.slider("β (center-imbalance weight)", 0.0, 2.0, 0.3, 0.1)
        gamma_f = st.slider("γ (arrival-gap weight)", 0.0, 2.0, 0.3, 0.1)
    else:
        alpha = beta = gamma_f = None

def run_train(algo, episodes, seed, N, max_steps, alpha, beta, gamma_f):
    logs = []
    if algo == "Baseline (PG)":
        tr = BaselinePGTrainer(N=N, seed=seed, max_steps=max_steps)
    else:
        tr = CMGTrainer(N=N, seed=seed, max_steps=max_steps, alpha=alpha, beta=beta, gamma_f=gamma_f)
    for _ in range(int(episodes)):
        stats = tr.run_episode()
        logs.append(stats)
    return logs

def extract_arrays(logs):
    cols = np.array([e["collisions"] for e in logs], dtype=float)
    fair = np.array([e["center_imbalance"] + e["arrival_gap"] for e in logs], dtype=float)
    proxy = proxy_exploitability(cols, fair)
    return cols, fair, proxy

if st.button("Train & Plot", type="primary"):
    with st.spinner("Running training..."):
        logs = run_train(algo_choice, episodes, seed, corridor_N, max_steps, alpha, beta, gamma_f)
        cols, fair, proxy = extract_arrays(logs)

    st.subheader("Results")
    k = max(5, len(proxy)//20)

    fig1 = plt.figure()
    plt.plot(moving_average(proxy, k=k))
    plt.title("Proxy exploitability (lower is better)")
    plt.xlabel("Episode"); plt.ylabel("Score")
    st.pyplot(fig1)

    fig2 = plt.figure()
    plt.plot(moving_average(cols, k=k))
    plt.title("Collisions per episode")
    plt.xlabel("Episode"); plt.ylabel("Collisions")
    st.pyplot(fig2)

    fig3 = plt.figure()
    plt.plot(moving_average(fair, k=k))
    plt.title("Fairness gap (center-imbalance + arrival-gap)")
    plt.xlabel("Episode"); plt.ylabel("Gap")
    st.pyplot(fig3)

    st.success("Done! Try adjusting weights or episodes and run again.")
else:
    st.info("Pick settings on the left, then click **Train & Plot**.")
