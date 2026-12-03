import sys, numpy as np, open3d as o3d, trimesh
sys.path.insert(0, r'C:/Users/howie/Desktop/physicalinfo/results/mmnorm_repro')
from eval_recon import *
depth = np.load('D:/rf_repro/runs/spoon_gt_depth.npy')
top0, fit0, med0, T0 = mesh_top_gt('D:/rf_repro/data/mito_processed_subset/031_spoon/uniform_10000.stl', depth)
mesh = trimesh.load('D:/rf_repro/data/mito_processed_subset/031_spoon/uniform_10000.stl')
samp = np.asarray(trimesh.sample.sample_surface(mesh, 200000, seed=0)[0])
full0 = (T0[:3, :3] @ samp.T).T + T0[:3, 3]
tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(depth)); tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(top_surface(full0)))
est = o3d.pipelines.registration.TransformationEstimationPointToPlane(o3d.pipelines.registration.TukeyLoss(k=0.003))
reg = o3d.pipelines.registration.registration_icp(src, tgt, 0.01, np.eye(4), est, o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200))
T = reg.transformation
top1 = top_surface((T[:3, :3] @ full0.T).T + T[:3, 3])
from scipy.spatial import cKDTree
d1, _ = cKDTree(depth).query(top1)
print('robust ICP: frac<5mm', np.mean(d1 < 0.005), 'median', np.median(d1)*1e3, 'mm; shift vs plain ICP top p80z', (np.percentile(top1[:,2],80)-np.percentile(top0[:,2],80))*1e3, 'mm')
np.save('D:/rf_repro/runs/spoon_gt_meshtop_robust.npy', top1)
S='D:/rf_repro/data/mmnorm_sample/sample_data/031_spoon/robot_collected/180_180_180/exp2'
for los in ['los','nlos']:
    rec=np.load(f'{S}/{los}/processed/radars/77_ghz/optimization/opt_output_optimization_result.npz')['points']
    r=evaluate(rec,top1); print(los,'author output vs robust mesh GT: pos %.1f mm paperF %.3f absF %.3f'%(r['position_error']*1e3,r['paper']['fscore'],r['absolute']['fscore']))
