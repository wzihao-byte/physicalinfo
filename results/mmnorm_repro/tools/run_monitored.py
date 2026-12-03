"""Run a command, log wall time, peak process-tree RSS and peak GPU memory used (device-wide, minus baseline)."""
import subprocess, sys, time, json, psutil, threading
import pynvml
cwd, log_json, cmd = sys.argv[1], 'D:/rf_repro/runs/monitor.jsonl', [sys.executable, '-u'] + sys.argv[2:]
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
base_gpu = pynvml.nvmlDeviceGetMemoryInfo(h).used
t0 = time.time()
p = subprocess.Popen(cmd, cwd=cwd)
peak_rss = 0; peak_gpu = 0
pp = psutil.Process(p.pid)
while p.poll() is None:
    try:
        rss = pp.memory_info().rss + sum(c.memory_info().rss for c in pp.children(recursive=True))
        peak_rss = max(peak_rss, rss)
    except psutil.Error:
        pass
    peak_gpu = max(peak_gpu, pynvml.nvmlDeviceGetMemoryInfo(h).used - base_gpu)
    time.sleep(1)
rec = {'cmd': cmd, 'cwd': cwd, 'returncode': p.returncode, 'wall_s': round(time.time() - t0, 1),
       'peak_rss_GB': round(peak_rss / 1e9, 2), 'peak_gpu_delta_GB': round(peak_gpu / 1e9, 2),
       'end': time.strftime('%Y-%m-%d %H:%M:%S')}
print('MONITOR', json.dumps(rec), flush=True)
with open(log_json, 'a') as f: f.write(json.dumps(rec) + '\n')
sys.exit(p.returncode)
