"""Independent check of mmNorm's SAR backprojection (stage 1 sum_img).

Re-derives the image at ~1.4k voxels (three lines through the SAR peak) with an exact
per-sample FMCW matched filter written from scratch in torch, using the raw ADC samples and
TX positions recovered from a normal_data*.npz file. Compares against the stored sum_img:
  * uniform  : (1/N) sum over all measurements
  * grouped  : the official CUDA wrapper's grouping (32768 measurements per call, each group
               normalised by its own count, then summed)
Usage: check_sar_exact.py <normal_data.npz> <out.json>
"""
import json
import sys

import numpy as np
import torch

C = 2.99792458e8
MIN_F = 77.5001e9
K = 58.6116e6 * 1e6 / 10e6          # Hz per ADC sample, as in image_processor.py
LAM = 299792458.0 / MIN_F
TX_OFF, RX_OFF = 0.005, LAM / 2
RX = np.array([[-TX_OFF - RX_OFF * 3, 0, 0], [-TX_OFF - RX_OFF * 2, 0, 0],
               [-TX_OFF - RX_OFF, 0, 0], [-TX_OFF, 0, 0]])  # 'almost-square' aperture


def main(path, out):
    d = np.load(path)
    img = d['sum_img']
    x, y, z = d['x_locs'], d['y_locs'], d['z_locs']
    centers = d['antenna_locs']                    # (4N,3) virtual phase centres
    ch = d['channels']                             # (N,512,4) raw ADC
    N = ch.shape[0]
    tx = centers.reshape(N, 4, 3)[:, 0, :] - RX[0] / 2
    assert np.allclose(centers.reshape(N, 4, 3) - tx[:, None, :], RX[None] / 2, atol=1e-6)
    a = np.abs(img)
    ix, iy, iz = np.unravel_index(np.argmax(a), a.shape)
    vox = [(i, iy, iz) for i in range(len(x))] + [(ix, j, iz) for j in range(len(y))] + \
          [(ix, iy, k) for k in range(len(z))]
    vox = np.array(vox)
    V = np.stack([x[vox[:, 0]], y[vox[:, 1]], z[vox[:, 2]]], 1)

    dev = 'cuda'
    Vt = torch.tensor(V, dtype=torch.float64, device=dev)
    rx = torch.tensor(RX, dtype=torch.float64, device=dev)
    n = torch.arange(512, device=dev, dtype=torch.float64)
    group = np.minimum(np.arange(N) // 32768, 10)
    counts = np.bincount(group)
    acc_u = torch.zeros(len(V), dtype=torch.complex128, device=dev)
    acc_g = torch.zeros(len(V), dtype=torch.complex128, device=dev)
    step = 64
    for s in range(0, N, step):
        t = torch.tensor(tx[s:s + step], dtype=torch.float64, device=dev)          # (m,3)
        sig = torch.tensor(ch[s:s + step], dtype=torch.complex128, device=dev)     # (m,512,4)
        fwd = torch.linalg.norm(Vt[:, None, :] - t[None], dim=-1)                  # (V,m)
        back = torch.linalg.norm(Vt[:, None, None, :] - t[None, :, None, :] - rx[None, None], dim=-1)  # (V,m,4)
        dist = fwd[..., None] + back + 0.15                                         # (V,m,4)
        ph = -2 * np.pi * dist[..., None] * (MIN_F + K * n) / C                      # (V,m,4,512)
        contrib = torch.einsum('vmrn,mnr->vm', torch.exp(1j * ph), sig)             # (V,m)
        w_g = torch.tensor(1.0 / counts[group[s:s + step]], device=dev, dtype=torch.float64)
        acc_u += contrib.sum(1) / N
        acc_g += (contrib * w_g[None]).sum(1)
    ref = img[vox[:, 0], vox[:, 1], vox[:, 2]]
    res = {'N_meas': int(N), 'groups': counts.tolist(), 'peak_voxel_xyz': V[len(x) + iy].tolist()}
    for name, acc in [('uniform', acc_u), ('grouped', acc_g)]:
        e = acc.cpu().numpy()
        ea, ra = np.abs(e), np.abs(ref)
        scale = float(np.dot(ea, ra) / np.dot(ea, ea))
        res[name] = {
            'mag_corr': float(np.corrcoef(ea, ra)[0, 1]),
            'scale_official_over_exact': scale,
            'rel_rmse_mag_after_scale': float(np.sqrt(np.mean((ra - scale * ea) ** 2)) / ra.max()),
            'peak_index_equal_per_line': [int(np.argmax(ea[sl])) == int(np.argmax(ra[sl]))
                                          for sl in (slice(0, len(x)), slice(len(x), len(x) + len(y)),
                                                     slice(len(x) + len(y), None))],
        }
    # Vertical profile, for the report figure
    zs = slice(len(x) + len(y), None)
    np.savez(out.replace('.json', '_profiles.npz'), V=V, official=ref, exact_uniform=acc_u.cpu().numpy(),
             exact_grouped=acc_g.cpu().numpy(), nx=len(x), ny=len(y))
    print(json.dumps(res, indent=1))
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
