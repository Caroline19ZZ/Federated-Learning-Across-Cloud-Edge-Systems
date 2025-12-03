# plots_grouped.py
import os
import pandas as pd
import matplotlib.pyplot as plt

# 数据文件目录
BASE = "outputs"
# 输出图片目录
OUT = "plots"
os.makedirs(OUT, exist_ok=True)

def draw_grouped(csv_path, group_col, title, outname):
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}
    round_col = next((cols[k] for k in ["round", "rounds", "epoch", "communication_round"] if k in cols), None)
    acc_col = next((cols[k] for k in ["accuracy", "acc", "test_accuracy", "val_accuracy"] if k in cols), None)
    g_col = cols.get(group_col.lower())

    if not (round_col and acc_col and g_col):
        print(f"[WARN] Missing expected columns in {csv_path}. Found columns: {list(df.columns)}")
        return

    plt.figure(figsize=(8, 5))
    for name, g in df.groupby(g_col):
        g = g.sort_values(round_col)
        plt.plot(g[round_col], g[acc_col], label=str(name), linewidth=2)
    plt.title(title)
    plt.xlabel("Communication Rounds")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    out_path = os.path.join(OUT, outname)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Saved: {out_path}")

# FedAvg (E1)
draw_grouped(
    csv_path=os.path.join(BASE, "results_E1.csv"),
    group_col="alpha",
    title="FedAvg under Different α",
    outname="combined_fedavg.png"
)

# FedProx (E2)
draw_grouped(
    csv_path=os.path.join(BASE, "results_E2.csv"),
    group_col="mu",
    title="FedProx with Different μ",
    outname="combined_fedprox.png"
)

# FedProx + DP (E3)
draw_grouped(
    csv_path=os.path.join(BASE, "results_E3.csv"),
    group_col="noise_multiplier",
    title="FedProx + Differential Privacy (nm)",
    outname="combined_fedprox_dp.png"
)
