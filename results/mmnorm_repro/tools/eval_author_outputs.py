import sys, json, numpy as np
sys.path.insert(0, r'C:/Users/howie/Desktop/physicalinfo/results/mmnorm_repro')
from eval_recon import *
S = 'D:/rf_repro/data/mmnorm_sample/sample_data/031_spoon/robot_collected/180_180_180/exp2'
P = 'D:/rf_repro/data/mito_processed_subset/031_spoon'
depth = depth_gt_radar_frame(f'{P}/robot_collected/180_180_180/exp2/los/processed/camera/camera_masks.pkl')
top, fit, rmse, T = mesh_top_gt(f'{P}/uniform_10000.stl', depth)
print('depth GT', len(depth), 'mesh-top GT', len(top), 'icp fit(<5mm)', round(fit, 3), 'median d', round(rmse*1000, 2), 'mm')
np.save('D:/rf_repro/runs/spoon_gt_depth.npy', depth); np.save('D:/rf_repro/runs/spoon_gt_meshtop.npy', top)
res = {}
for los in ['los', 'nlos']:
    rec = np.load(f'{S}/{los}/processed/radars/77_ghz/optimization/opt_output_optimization_result.npz')['points']
    for gname, gt in [('depth', depth), ('meshtop', top)]:
        r = evaluate(rec, gt)
        res[f'{los}_{gname}'] = r
        print(los, gname, 'pos_err %.1f mm' % (r['position_error']*1e3), 'paperF %.3f (P %.3f R %.3f)' % (r['paper']['fscore'], r['paper']['precision'], r['paper']['recall']),
              'absF %.3f' % r['absolute']['fscore'], 'xy %.1f mm' % (r['xy_centroid_err']*1e3), 'pt err med %.1f mm' % (r['paper']['point_err_median']*1e3))
json.dump(res, open('D:/rf_repro/runs/author_outputs_eval.json', 'w'), indent=1)
