import pandas as pd, numpy as np, matplotlib.pyplot as plt
df = pd.read_csv(r"runs/rbase_full5final_span/faithfulness_test.csv")

summ = {
    "N": len(df),
    "mean_delta": float(df["faithfulness_delta"].mean()),
    "median_delta": float(df["faithfulness_delta"].median()),
    "p75_delta": float(df["faithfulness_delta"].quantile(0.75)),
    "pct_ge_0_10": float((df["faithfulness_delta"]>=0.10).mean()*100),
    "pct_ge_0_20": float((df["faithfulness_delta"]>=0.20).mean()*100),
    "pct_ge_0_30": float((df["faithfulness_delta"]>=0.30).mean()*100),
}
pd.DataFrame([summ]).to_csv(r"runs/rbase_full5final_span/faithfulness_summary.csv", index=False)
print(summ)

plt.figure(figsize=(6,4))
df["faithfulness_delta"].plot(kind="hist", bins=40)
plt.xlabel("Δp (orig − masked)"); plt.ylabel("Count"); plt.title("Faithfulness Δp Histogram")
plt.tight_layout()
plt.savefig(r"runs/rbase_full5final_span/faithfulness_hist.png", dpi=200)
