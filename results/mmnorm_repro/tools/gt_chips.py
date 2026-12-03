import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, r'C:/Users/howie/Desktop/physicalinfo/results/mmnorm_repro')
from eval_recon import *
B='D:/rf_repro/data/mito_raw_sample/001_chips_can'
depth=depth_gt_radar_frame(f'{B}/robot_collected/90_90_270/exp2/los/processed/camera/camera_masks.pkl')
top,fit,med,T=mesh_top_gt(f'{B}/uniform_10000.stl',depth)
print('depth',len(depth),'meshtop',len(top),'fit',round(fit,3),'median',round(med*1e3,2),'mm')
print('depth z pct',np.percentile(depth[:,2],[5,50,80,95]),'mesh',np.percentile(top[:,2],[5,50,80,95]))
r=evaluate(top,depth); print('mesh-top vs depth: F1.5cm',r['absolute']['fscore'],'F5mm',fscore(top,depth,0.005)['fscore'])
np.save('D:/rf_repro/runs/chips_gt_depth.npy',depth); np.save('D:/rf_repro/runs/chips_gt_meshtop.npy',top)
fig,ax=plt.subplots(2,1,figsize=(10,8))
for p,c,l in [(depth,'0.6','depth GT'),(top,'tab:blue','ICP mesh top')]:
    ax[0].scatter(p[:,0],p[:,1],s=1,c=c,label=l); ax[1].scatter(p[:,1],p[:,2],s=1,c=c,label=l)
ax[0].legend(markerscale=8); ax[0].set_aspect('equal'); ax[1].set_aspect('equal'); ax[1].set_xlabel('y'); ax[1].set_ylabel('z')
plt.tight_layout(); plt.savefig('D:/rf_repro/runs/figs/chips_gt.png',dpi=100)
