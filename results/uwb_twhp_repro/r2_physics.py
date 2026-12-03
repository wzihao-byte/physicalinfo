"""Round 2, path A: model-free position readout from raw UWB range profiles (no network, no fitting to mocap).

Per frame:
  * foreground = complex profile - background (empty-room file, or the file's own complex temporal mean)
  * A1 range: total foreground power over the 64 channels per range bin; peak bin -> two-way distance
  * A2 image: delay-and-sum over a horizontal grid at z = 1.0 m using the published antenna positions:
        I(P) = | sum_c fg_c(d_c(P)) * exp(sign * j*2*pi*f0*d_c(P)/c0) |^2,  d_c(P) = |T_c-P| + |R_c-P|
    computed for both phase signs; which sign focuses is decided later on train files by peak energy.
Ground truth (stored for evaluation only): 16-joint centroid C and the channel-mean two-way distance to C.

usage: python -E -X utf8 r2_physics.py <data_info.mat> <out_npz> <frame_stride> <bg_npy|-> <mat files...>
"""
import os
import sys
import time
import numpy as np
import h5py
import scipy.io as sio
import torch

INFO = sys.argv[1]; OUT = sys.argv[2]; STRIDE = int(sys.argv[3])
BG = None if sys.argv[4] == '-' else np.load(sys.argv[4])
FILES = []
for _a in sys.argv[5:]:                            # .mat files or directories of them
    FILES += sorted(os.path.join(_a, f) for f in os.listdir(_a) if f.endswith('.mat')) if os.path.isdir(_a) else [_a]
TRANS = os.environ.get('R2_PHYS_T', '')       # optional intervention control: fgmirror | fgshift<k>
MX = np.load(os.path.join(os.path.dirname(os.path.abspath(OUT)), 'mirror_perm.npy'))[0]
C0 = 299792458.0
D0, DD = 4.6875, 0.0234375          # part1 two-way range axis (m)
XS = np.arange(-3.0, 3.0001, 0.03); YS = np.arange(1.5, 9.0001, 0.03); ZIMG = 1.0


def main():
    info = sio.loadmat(INFO, squeeze_me=True, struct_as_record=False)['data_info']
    a = np.asarray(info.antenna_posi, np.float64); f0 = float(info.f0)
    T = a[0].T.copy(); R = a[1].T.copy(); T[:, 2] += 1.2; R[:, 2] += 1.2      # absolute, array centre z = 1.2 m
    dev = 'cuda'
    gx, gy = np.meshgrid(XS, YS, indexing='ij')
    G = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, ZIMG)], 1)          # [Ng, 3]
    dG = np.linalg.norm(G[:, None] - T[None], axis=2) + np.linalg.norm(G[:, None] - R[None], axis=2)  # [Ng, 64]
    u = torch.tensor((dG - D0) / DD, device=dev, dtype=torch.float32)
    i0 = torch.clamp(u.floor().long(), 0, 510); w = (u - i0.float()).clamp(0, 1)
    valid = ((u >= 0) & (u <= 511)).float()
    ph = torch.tensor(2 * np.pi * f0 * dG / C0, device=dev, dtype=torch.float32)
    steer = {+1: torch.polar(valid, ph), -1: torch.polar(valid, -ph)}            # [Ng, 64] complex
    ch = torch.arange(64, device=dev)[None, :].expand_as(i0)
    rec = {k: [] for k in ['file', 'frame', 'C', 'd_gt', 'd_peak', 'pk_pos', 'pk_neg', 'e_pos', 'e_neg',
                           'c_pos', 'c_neg', 'gt_action', 'pow_peak', 'pow_med']}
    t0 = time.time()
    for fi, path in enumerate(FILES):
        with h5py.File(path, 'r') as f:
            s = (np.asarray(f['radar_data_real'], np.float32) + 1j * np.asarray(f['radar_data_imag'], np.float32))
            joint = np.asarray(f['joint'], np.float32); conf = np.asarray(f['conf'], np.float32)
            action = np.asarray(f['action'], np.float32)
        bg = BG if BG is not None else s.mean(0)
        frames = np.arange(25, s.shape[0], STRIDE)
        for k0 in range(0, len(frames), 16):
            fr = frames[k0:k0 + 16]
            fg = torch.tensor((s[fr] - bg[None]).astype(np.complex64), device=dev)   # [B, 64, 512]
            if TRANS == 'fgmirror':          # control: the same foreground mirror the networks received
                fg = fg[:, torch.as_tensor(MX, device=dev)]
            elif TRANS.startswith('fgsteer'):   # far-field azimuth steer, same code path as r2_infer.steer
                du = float(TRANS[7:]); SX = T[:, 0] + R[:, 0]
                dpath = torch.as_tensor(-SX * du, device=dev, dtype=torch.float32)
                src = torch.arange(512, device=dev, dtype=torch.float32)[None, :] - (dpath / DD)[:, None]
                j0 = src.floor().clamp(0, 510).long(); ww = (src - j0.float()).clamp(0, 1)
                vv = ((src >= 0) & (src <= 511)).float()
                cc = torch.arange(64, device=dev)[:, None].expand(-1, 512)
                fg = (fg[:, cc, j0] * (1 - ww) + fg[:, cc, j0 + 1] * ww) * vv
                fg = fg * torch.polar(torch.ones(64, device=dev), (2 * np.pi * f0 / C0) * dpath)[None, :, None]
            elif TRANS.startswith('fgshift'):
                k = int(TRANS[7:]); z = torch.zeros_like(fg)
                if k > 0:
                    z[..., k:] = fg[..., :-k]
                else:
                    z[..., :k] = fg[..., -k:]
                fg = z
            pw = (fg.abs() ** 2).sum(1)                                               # [B, 512]
            pk = pw.argmax(1).cpu().numpy()
            # linear interpolation of each channel's profile at d_c(P)
            v0 = fg[:, ch, i0]; v1 = fg[:, ch, i0 + 1]                                # [B, Ng, 64]
            val = v0 * (1 - w) + v1 * w
            for sign, key in [(+1, 'pos'), (-1, 'neg')]:
                img = ((val * steer[sign]).sum(2).abs() ** 2)                         # [B, Ng]
                e, j = img.max(1)
                rec['pk_' + key].append(G[j.cpu().numpy(), :2]); rec['e_' + key].append(e.cpu().numpy())
                rec['c_' + key].append((e / img.mean(1)).cpu().numpy())
            for b, t in enumerate(fr):
                P = joint.shape[2]
                v = conf[t].reshape(-1) > 0.9
                g = joint[t].reshape(16, 3, P, order='F').transpose(2, 0, 1)[v]
                Cg = g[0].mean(0) if len(g) == 1 else np.full(3, np.nan)
                rec['file'].append(fi); rec['frame'].append(t); rec['C'].append(Cg)
                rec['d_gt'].append(float(np.mean(np.linalg.norm(T - Cg, axis=1) + np.linalg.norm(R - Cg, axis=1))))
                rec['d_peak'].append(D0 + DD * pk[b])
                rec['gt_action'].append(int(action[t].reshape(-1)[v][0]) if len(g) == 1 else -1)
                rec['pow_peak'].append(float(pw[b].max())); rec['pow_med'].append(float(pw[b].median()))
        print(f'{fi + 1}/{len(FILES)} {os.path.basename(path)} frames {len(frames)} '
              f'{(time.time() - t0) / 60:.1f} min', flush=True)
    out = {('file_idx' if k == 'file' else k): (np.concatenate(v) if k.startswith(('pk_', 'e_', 'c_')) else np.array(v))
           for k, v in rec.items()}
    out['files'] = np.array([os.path.basename(f) for f in FILES]); out['bg'] = 'file' if BG is not None else 'mean'
    np.savez_compressed(OUT, **out)
    print('saved', OUT)


if __name__ == '__main__':
    main()
