"""Round 2, path B: run the released checkpoints on raw N1_H1 radar windows under known input interventions.

Conditions (see protocol_r2.md):
  orig            unchanged input
  mirror          channels permuted so that every TX and RX position maps to x -> -x (scene mirrored in x)
  randperm        fixed random channel permutation (control: destroys inter-channel geometry)
  shift{k}        whole range profile shifted by k bins (k bins = k * 0.0234375 m two-way), zero fill
  fgshift{k}      background kept, only (profile - background) shifted by k bins
  freeze          the 26-frame window replaced by 26 copies of its last frame

Per window and condition the decoded detections (objectness > 0.9, 3D NMS IoU 0.1, as in test.py) are kept,
up to 4 per window, together with the last-frame ground truth.

usage: python -E -X utf8 r2_infer.py <baseline_repo> <out_npz> <split:time|subject> <stride> <bg_npy|-> <mat files...>
"""
import os
import sys
import time
import numpy as np
import h5py
import torch

repo = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])
SPLIT = sys.argv[3]
STRIDE = int(sys.argv[4])
BG = None if sys.argv[5] == '-' else np.load(os.path.abspath(sys.argv[5]))   # complex [64, 512]
FILES = []
for _a in sys.argv[6:]:                            # .mat files or directories of them
    _a = os.path.abspath(_a)
    FILES += sorted(os.path.join(_a, f) for f in os.listdir(_a) if f.endswith('.mat')) if os.path.isdir(_a) else [_a]
PERM = np.load(os.path.join(os.path.dirname(OUT), 'mirror_perm.npy'))
MX = PERM[0]
RP = np.random.default_rng(12345).permutation(64)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
os.chdir(repo)
from core.config import cfg  # noqa: E402
from nets.model import get_pose_net  # noqa: E402
from nets.loss import decode_pose, decode_action  # noqa: E402
from baseline_nms import nms_3d_boxes  # noqa: E402
SEQ = cfg.seq_len
KMAX = 4
SHIFTS = [-40, -20, 20, 40]
CONDS = ['orig', 'mirror', 'randperm'] + [f'shift{k:+d}' for k in SHIFTS] + \
    ([f'fgshift{k:+d}' for k in SHIFTS] if BG is not None else []) + ['freeze']
if os.environ.get('R2_CONDS'):                     # optional subset, e.g. "orig,fgshift-40,fgshift+40"
    CONDS = os.environ['R2_CONDS'].split(',')
DEV = 'cuda'


def load_net(split):
    ck = torch.load(os.path.join(repo, f'results_under_the_{split}-based_split', 'snapshot.pth.tar'),
                    map_location='cpu', weights_only=True)
    net = get_pose_net(cfg, False)
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in ck['network'].items()}
    net.load_state_dict(sd, strict=True)
    return net.to(DEV).eval()


def shift(s, k):
    """s [..., 512] torch; content moves to larger range for k > 0; vacated bins are zero."""
    out = torch.zeros_like(s)
    if k > 0:
        out[..., k:] = s[..., :-k]
    else:
        out[..., :k] = s[..., -k:]
    return out


def transform(s, cond, bg):
    """s: float [2, F, 64, 512] (real, imag) on GPU; bg: [2, 1, 64, 512] or None."""
    if cond in ('orig', 'freeze'):
        return s
    if cond == 'mirror':
        return s[:, :, torch.as_tensor(MX, device=DEV)]
    if cond == 'randperm':
        return s[:, :, torch.as_tensor(RP, device=DEV)]
    if cond.startswith('shift'):
        return shift(s, int(cond[5:]))
    if cond.startswith('fgshift'):
        return bg + shift(s - bg, int(cond[7:]))
    if cond == 'fgmirror':      # added after the first run: mirror only (profile - background), room kept
        return bg + (s - bg)[:, :, torch.as_tensor(MX, device=DEV)]
    if cond.startswith('fgsteer'):   # added post hoc: far-field azimuth steer of the foreground, gains untouched
        return bg + steer(s - bg, float(cond[7:]))
    raise ValueError(cond)


SX = np.load(os.path.join(os.path.dirname(OUT), 'sum_x.npy')).astype(np.float64)   # x_TX + x_RX per channel
F0, C0, DD = 2.5e9, 299792458.0, 0.0234375


def steer(fg, du):
    """Move the foreground scene by du in sin(azimuth): channel c gets the extra two-way path -SX_c*du
    (fractional range-bin shift by linear interpolation, plus the carrier phase at f0). Sign convention:
    data phase follows exp(+j*2*pi*f0*d/c0), the convention that focused in r2_physics."""
    dpath = torch.as_tensor(-SX * du, device=DEV, dtype=torch.float32)          # [64] metres, two-way
    re, im = fg[0], fg[1]                                                       # [F, 64, 512]
    src = torch.arange(512, device=DEV, dtype=torch.float32)[None, :] - (dpath / DD)[:, None]   # [64, 512]
    i0 = src.floor().clamp(0, 510).long(); w = (src - i0.float()).clamp(0, 1)
    valid = ((src >= 0) & (src <= 511)).float()
    ch = torch.arange(64, device=DEV)[:, None].expand(-1, 512)

    def interp(x):
        return (x[:, ch, i0] * (1 - w) + x[:, ch, i0 + 1] * w) * valid
    re2, im2 = interp(re), interp(im)
    ph = (2 * np.pi * F0 / C0) * dpath                                          # [64]
    c, s_ = torch.cos(ph)[None, :, None], torch.sin(ph)[None, :, None]
    return torch.stack([re2 * c - im2 * s_, re2 * s_ + im2 * c])


def to_input(s, starts, freeze):
    st = torch.as_tensor(starts, device=DEV)
    idx = (st[:, None] + SEQ - 1).expand(-1, SEQ) if freeze else st[:, None] + torch.arange(SEQ, device=DEV)
    x = torch.cat([s[0][idx], s[1][idx]], 1)                     # [B, 52, 64, 512]
    return x.permute(0, 1, 3, 2).contiguous()                    # [B, 52, 512, 64]


@torch.no_grad()
def infer(net, x):
    out = net(x)
    obj, box, kpt = decode_pose(out)
    ap, ac = decode_action(out)
    obj, box, kpt, ap = obj.cpu(), box.cpu(), kpt.cpu(), ap.cpu()
    B = x.shape[0]
    n = np.zeros(B, np.int8); K = np.full((B, KMAX, 16, 3), np.nan, np.float32)
    sc = np.full((B, KMAX), np.nan, np.float32); pr = np.full((B, KMAX, 8), np.nan, np.float32)
    for b in range(B):
        m = obj[b] > 0.9
        keep = nms_3d_boxes(box[b][m], obj[b][m], iou_threshold=0.1)[:KMAX]
        k = len(keep); n[b] = k
        if k:
            K[b, :k] = kpt[b][m][keep].numpy(); sc[b, :k] = obj[b][m][keep].numpy()
            pr[b, :k] = ap[b][m][keep].numpy()
    return n, K, sc, pr


def main():
    net = load_net(SPLIT)
    torch.backends.cudnn.benchmark = True
    bg = None
    if BG is not None:
        bg = torch.tensor(np.stack([BG.real, BG.imag])[:, None].astype(np.float32), device=DEV)
    rec = {c: dict(n=[], k=[], s=[], p=[]) for c in CONDS}
    meta = dict(file=[], frame=[], gt=[], gt_action=[])
    t0 = time.time()
    for fi, path in enumerate(FILES):
        with h5py.File(path, 'r') as f:
            s = torch.tensor(np.stack([np.asarray(f['radar_data_real'], np.float32),
                                       np.asarray(f['radar_data_imag'], np.float32)]), device=DEV)
            joint = np.asarray(f['joint'], np.float32); conf = np.asarray(f['conf'], np.float32)
            action = np.asarray(f['action'], np.float32)
        starts = np.arange(0, s.shape[1] - SEQ + 1, STRIDE)
        for st in starts:
            t = st + SEQ - 1
            P = joint.shape[2]
            v = conf[t].reshape(-1) > 0.9
            g = joint[t].reshape(16, 3, P, order='F').transpose(2, 0, 1)[v]
            meta['file'].append(fi); meta['frame'].append(t)
            meta['gt'].append(g[0] if len(g) == 1 else np.full((16, 3), np.nan, np.float32))
            meta['gt_action'].append(int(action[t].reshape(-1)[v][0]) if len(g) == 1 else -1)
        for cond in CONDS:
            sc_ = transform(s, cond, bg)
            for c0 in range(0, len(starts), 32):
                n, K, sc, pr = infer(net, to_input(sc_, starts[c0:c0 + 32], cond == 'freeze'))
                r = rec[cond]; r['n'].append(n); r['k'].append(K); r['s'].append(sc); r['p'].append(pr)
            del sc_
        print(f'{fi + 1}/{len(FILES)} {os.path.basename(path)} windows {len(starts)} '
              f'elapsed {(time.time() - t0) / 60:.1f} min', flush=True)
    out = {'files': np.array([os.path.basename(f) for f in FILES]), 'conds': np.array(CONDS),
           'file_idx': np.array(meta['file']), 'frame': np.array(meta['frame']),
           'gt': np.stack(meta['gt']), 'gt_action': np.array(meta['gt_action']), 'stride': STRIDE,
           'mirror_perm': MX, 'rand_perm': RP}
    for c in CONDS:
        r = rec[c]
        out[f'{c}__n'] = np.concatenate(r['n']); out[f'{c}__k'] = np.concatenate(r['k'])
        out[f'{c}__s'] = np.concatenate(r['s']); out[f'{c}__p'] = np.concatenate(r['p'])
    np.savez_compressed(OUT, **out)
    print('saved', OUT, flush=True)


if __name__ == '__main__':
    main()
