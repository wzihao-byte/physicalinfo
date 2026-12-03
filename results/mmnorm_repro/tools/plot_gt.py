import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S='D:/rf_repro/data/mmnorm_sample/sample_data/031_spoon/robot_collected/180_180_180/exp2'
d=np.load('D:/rf_repro/runs/spoon_gt_depth.npy'); m=np.load('D:/rf_repro/runs/spoon_gt_meshtop.npy')
r=np.load(f'{S}/los/processed/radars/77_ghz/optimization/opt_output_optimization_result.npz')['points']
fig,ax=plt.subplots(2,1,figsize=(11,8))
for p,c,l in [(d,'0.6','depth GT'),(m,'tab:blue','ICP mesh top'),(r,'tab:red','mmNorm (author output)')]:
    ax[0].scatter(p[:,0],p[:,1],s=1,c=c,label=l); ax[1].scatter(p[:,0],p[:,2],s=1,c=c,label=l)
ax[0].set_ylabel('y (m)'); ax[1].set_ylabel('z (m)'); ax[1].set_xlabel('x (m)'); ax[0].legend(markerscale=8); ax[0].set_aspect('equal'); ax[1].set_aspect('equal')
ax[0].set_title('spoon LOS, radar frame: top view / side view')
plt.tight_layout(); plt.savefig('D:/rf_repro/runs/figs/spoon_gt_vs_author.png',dpi=110)
print(np.percentile(d[:,2],[5,20,50,80,95]), np.percentile(m[:,2],[5,20,50,80,95]), np.percentile(r[:,2],[5,20,50,80,95]))
