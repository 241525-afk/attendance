import pandas as pd

d = pd.read_csv("reports/liveness_v2.csv")
d = d[d.norm_mode == "div255"]
live = d[d.label == 1].margin
spoof = d[d.label == 0].margin

print("live frames:", len(live), " spoof frames:", len(spoof))
print("thr   BPCER(live reject)  APCER(spoof accept)  ACER")
for t in [0, 1, 2, 3, 4, 5]:
    bpcer = (live < t).mean()
    apcer = (spoof >= t).mean()
    print(f"{t:>3}   {bpcer:8.3f}            {apcer:8.3f}          {(bpcer+apcer)/2:6.3f}")