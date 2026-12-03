"""Load the released checkpoints into the official model code and probe them without radar data.

  * strict state-dict load, parameter count, forward-pass shape and speed on the local GPU
  * a no-echo control: an all-zero radar window. Any person the model reports here comes from
    the learned prior (positions/poses it outputs without RF evidence).

Usage (imports the official `core`, `nets` from the checkout; torch lives in the user site, so no -I):
  python -E -X utf8 <this file> <baseline_repo_dir> <out_json>
"""
import os
import sys
import json
import time
import numpy as np
import torch

repo = os.path.abspath(sys.argv[1])
OUT_JSON = os.path.abspath(sys.argv[2])   # resolve before chdir
sys.path.insert(0, repo)
os.chdir(repo)
from core.config import cfg  # noqa: E402
from nets.model import get_pose_net  # noqa: E402
from nets.loss import decode_pose, decode_action  # noqa: E402

ACTIONS = ['Sitting', 'Squatting', 'Standing', 'Punching', 'Kicking', 'Bending', 'Waving', 'Walking']


def load(split):
    ck = torch.load(os.path.join(repo, f'results_under_the_{split}-based_split', 'snapshot.pth.tar'),
                    map_location='cpu', weights_only=True)
    net = get_pose_net(cfg, False)
    sd = ck['network']
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)   # raises on any missing/unexpected key
    return ck, net


def main(out_json):
    res = {}
    for split in ['time', 'subject']:
        ck, net = load(split)
        net = net.cuda().eval()
        n_par = sum(p.numel() for p in net.parameters())
        r = dict(epoch=int(ck['epoch']), params=int(n_par), keys=sorted(ck.keys()))
        x0 = torch.zeros(4, cfg.seq_len * 2, 512, 64, device='cuda')
        with torch.no_grad():
            out = net(x0)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(5):
                out = net(x0)
            torch.cuda.synchronize(); r['ms_per_window'] = (time.time() - t) / 20 * 1000
            obj, box, kpt = decode_pose(out); ap, ac = decode_action(out)
        obj = obj[0].cpu().numpy(); kpt = kpt[0].cpu().numpy(); ap = ap[0].cpu().numpy()
        keep = obj > 0.9
        r['zero_input'] = dict(n_queries_above_0p9=int(keep.sum()), max_obj=float(obj.max()),
                               top5_obj=np.sort(obj)[-5:][::-1].tolist())
        top = np.argsort(obj)[-3:][::-1]
        r['zero_input']['top3'] = [dict(obj=float(obj[q]), centroid=kpt[q].mean(0).round(3).tolist(),
                                        action=ACTIONS[int(ap[q].argmax())], action_prob=float(ap[q].max()))
                                   for q in top]
        res[split] = r
        print(split, json.dumps(r, indent=1))
        del net, ck; torch.cuda.empty_cache()
    json.dump(res, open(out_json, 'w'), indent=1)


if __name__ == '__main__':
    main(OUT_JSON)
