import sys, numpy as np
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"D:\MMFi_Dataset")
def env_of(s): return f"E0{(int(s[1:]) - 1) // 10 + 1}"
# 1) mmWave column stats
cols = []
for s in ["S01", "S15", "S28", "S33"]:
    for a in ["A02", "A06", "A14", "A26"]:
        d = ROOT / env_of(s) / s / a / "mmwave"
        for f in sorted(d.glob("frame*.bin"))[::5]:
            x = np.frombuffer(open(f, "rb").read(), dtype=np.float64).reshape(-1, 5)
            if len(x): cols.append(x)
X = np.concatenate(cols)
for j in range(5):
    v = X[:, j]
    print(f"col{j}: p1={np.percentile(v,1):.3f} p50={np.percentile(v,50):.3f} p99={np.percentile(v,99):.3f} "
          f"frac0={np.mean(v==0):.3f} frac<0={np.mean(v<0):.3f} nuniq={len(np.unique(v))}")
# 2) frozen joints per action, all 40 subjects
subs = [f"S{i:02d}" for i in range(1, 41)]
acts = [f"A{i:02d}" for i in range(1, 28)]
names = ["Hip","RHip","RKnee","RAnkle","LHip","LKnee","LAnkle","Spine","Thorax","Neck","Head","LSho","LElb","LWri","RSho","RElb","RWri"]
frozen = np.zeros((27, 17)); wr_speed = np.zeros((27, 40, 2))
for ai, a in enumerate(acts):
    for si, s in enumerate(subs):
        gt = np.load(ROOT / env_of(s) / s / a / "ground_truth.npy")
        step = np.linalg.norm(np.diff(gt, axis=0), axis=-1)  # (296,17)
        frozen[ai] += (step.max(0) < 1e-6)
        wr_speed[ai, si] = step[:, [13, 16]].mean(0) * 10.0
print("\nfraction of subjects in which a joint never moves (rows=action):")
print("act  " + " ".join(f"{n[:5]:>5}" for n in names))
for ai, a in enumerate(acts):
    print(a, " ".join(f"{frozen[ai,j]/40:5.2f}" for j in range(17)))
print("\nmean wrist speed m/s (L,R) per action, mean over subjects, and between-subject CV:")
for ai, a in enumerate(acts):
    m = wr_speed[ai].mean(0); cv = wr_speed[ai].std(0) / (m + 1e-9)
    print(a, f"L={m[0]:.3f} R={m[1]:.3f}  cvL={cv[0]:.2f} cvR={cv[1]:.2f}")
