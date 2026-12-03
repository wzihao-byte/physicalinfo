import re, time, numpy as np
import pycuda.autoinit, pycuda.driver as drv
from pycuda.compiler import SourceModule
def kern(root):
    s = open(rf'{root}/src/data_processing/cuda/py_image_gpu.py').read()
    return SourceModule(re.search(r'SourceModule\("""(.*?)"""\)', s, re.S).group(1)).get_function('cuda_image')
nx, ny, nz = 100, 100, 50; A = 8192; S = 4096
x = np.linspace(0, .1, nx).astype(np.float32); y = np.linspace(0, .1, ny).astype(np.float32); z = np.linspace(-.45, -.4, nz).astype(np.float32)
ant = (np.random.rand(A, 3) * [0.4, 0.6, 0]).astype(np.float32); mr = np.random.randn(A * S).astype(np.float32); mi = np.random.randn(A * S).astype(np.float32)
rx = np.zeros((4, 3), np.float32)
out = {}
for name, root in [('double', 'D:/rf_repro/code/mmNorm'), ('float', 'D:/rf_repro/code/mmNorm_fast')]:
    f = kern(root); pr = np.zeros(nx*ny*nz, np.float32); pi_ = np.zeros_like(pr)
    t = time.time()
    f(drv.Out(pr), drv.Out(pi_), drv.In(x), drv.In(y), drv.In(z), drv.In(ant), drv.In(mr), drv.In(mi), drv.In(rx),
      np.float32(5.86e6), np.float32(0.003868), np.float32(0.00624), np.int32(nx), np.int32(ny), np.int32(nz), np.int32(A), np.int32(4), np.int32(S), np.int32(0), np.int32(1), np.int32(1),
      block=(512, 1, 1), grid=(nx*ny*nz//512 + 1, 1))
    drv.Context.synchronize(); dt = time.time() - t
    out[name] = (dt, pr.copy(), pi_.copy())
    print(name, f'{dt:.2f}s', f'{nx*ny*nz*A/dt/1e9:.2f} G voxel-antenna/s')
a = out['double'][1] + 1j*out['double'][2]; b = out['float'][1] + 1j*out['float'][2]
print('rel diff |a-b|/|a| max', np.max(np.abs(a-b))/np.max(np.abs(a)))
