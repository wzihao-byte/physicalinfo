"""Diagnostic D: how much of the within-class, between-recording speed variance is body size?
Subject arm length (shoulder->elbow->wrist, H36M 11-12-13 / 14-15-16) and height proxy (head 10 to ankles 3/6),
median over all frames of all that subject's recordings. Cross-validated by subject (5 folds as in the paper):
template b(C) vs b(C) + per-class slope on log(arm length)."""
import numpy as np, json, sys
from pathlib import Path
CACHE=r"D:\datasets\mmfi\readout_cache"
t=np.load(r"C:\Users\howie\Desktop\physicalinfo\results\targets_sg5.npz")
subj,lab,y=t["subject"].astype(int),t["label"].astype(int),t["y"]
arm=np.zeros(41); hgt=np.zeros(41)
for e in ["E01","E02","E03","E04"]:
    g=np.load(f"{CACHE}\{e}\gt.npy",mmap_mode="r")
    for s in range(g.shape[0]//27):
        G=np.asarray(g[s*27:(s+1)*27:3,::10])  # subsample
        L=lambda a,b: np.linalg.norm(G[...,a,:]-G[...,b,:],axis=-1)
        sid=(int(e[-1])-1)*10+s+1
        arm[sid]=np.median((L(11,12)+L(12,13)+L(14,15)+L(15,16))/2)
        hgt[sid]=np.median(G[...,[3,6],1].mean(-1)-G[...,10,1])
# recording means
key=subj*100+lab; ks,inv=np.unique(key,return_inverse=True)
yr=np.bincount(inv,y)/np.bincount(inv); sr=ks//100; lr=ks%100
out={}
for name,cov in [("arm",arm),("height",hgt),("arm+height",None)]:
    eb=ep=0.0
    for f in range(5):
        te=(sr-1)%5==f; tr=~te
        for c in range(27):
            m_tr=tr&(lr==c); m_te=te&(lr==c)
            X=lambda m: np.c_[np.ones(m.sum()), np.log(arm[sr[m]]), np.log(hgt[sr[m]])] if cov is None else np.c_[np.ones(m.sum()), np.log(cov[sr[m]])]
            b=yr[m_tr].mean()
            w,*_=np.linalg.lstsq(X(m_tr),yr[m_tr],rcond=None)
            eb+=((yr[m_te]-b)**2).sum(); ep+=((yr[m_te]-X(m_te)@w)**2).sum()
    out[name]={"R2_between_recording_from_body_size":round(1-ep/eb,3)}
# per-class correlation between recording-mean speed residual and arm length
r=yr-np.array([yr[lr==c].mean() for c in range(27)])[lr]
out["corr_resid_vs_log_arm"]=round(float(np.corrcoef(r,np.log(arm[sr]))[0,1]),3)
out["corr_resid_vs_log_height"]=round(float(np.corrcoef(r,np.log(hgt[sr]))[0,1]),3)
# subject-level share: how much of between-recording residual variance is a per-subject constant
sm=np.array([r[sr==s].mean() for s in range(1,41)])
out["share_between_recording_var_that_is_subject_constant"]=round(float((sm[sr-1]**2).mean()/(r**2).mean()),3)
out["arm_m_range"]=[round(float(arm[1:].min()),3),round(float(arm[1:].max()),3)]
out["height_proxy_m_range"]=[round(float(hgt[1:].min()),3),round(float(hgt[1:].max()),3)]
json.dump(out,open("diag_d.json","w"),indent=1); print(json.dumps(out,indent=1))
