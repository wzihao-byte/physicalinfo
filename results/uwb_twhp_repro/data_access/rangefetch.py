"""Parallel, resumable HTTP range downloader for Science Data Bank (SciDB) files.

SciDB serves each file at https://china.scidb.cn/download?fileId=<id>&traceId=<uuid> with HTTP range
support, at roughly 0.75 MB/s per connection, so several connections are used in parallel.

Job file (JSON): {"conn": 8, "piece": 16777216,
                  "parts": [{"id": <fileId>, "start": a, "end": b,   # inclusive local byte range
                             "out": <path>, "out_offset": o}]}       # bytes go to out[o + (x - a)]
Finished pieces are appended to <job>.done, so the job can be restarted.

usage: python -I rangefetch.py <job.json>
"""
import json
import os
import sys
import threading
import time
import uuid
import queue
import random
import requests

URL = 'https://china.scidb.cn/download'
HDR = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.scidb.cn/'}


def main(job_path):
    job = json.load(open(job_path))
    conn, piece = job.get('conn', 8), job.get('piece', 16 << 20)
    done_path = job_path + '.done'
    done = {}
    if os.path.exists(done_path):
        for line in open(done_path):
            if line.strip():
                i, a, b = line.split(); done.setdefault(i, []).append((int(a), int(b)))
    stagger = job.get('stagger', 0)
    q = queue.Queue()
    total = 0
    for p in job['parts']:
        if not os.path.exists(p['out']):
            open(p['out'], 'wb').close()
            os.system(f'fsutil sparse setflag "{p["out"]}" >NUL')
        # uncovered gaps of [start, end] given finished intervals (any earlier piece size)
        gaps, a = [], p['start']
        for s, e in sorted(done.get(p['id'], [])):
            if e < a or s > p['end']:
                continue
            if s > a:
                gaps.append((a, s - 1))
            a = max(a, e + 1)
        if a <= p['end']:
            gaps.append((a, p['end']))
        for ga, ge in gaps:
            a = ga
            while a <= ge:
                b = min(a + piece - 1, ge)
                q.put((p, a, b)); total += b - a + 1
                a = b + 1
    print(f'{q.qsize()} pieces, {total / 2**30:.2f} GiB to fetch', flush=True)
    lock = threading.Lock()
    got = [0]
    err = [0]
    t0 = time.time()

    def worker(k):
        f_cache = {}
        time.sleep(k * stagger)
        while True:
            try:
                p, a, b = q.get_nowait()
            except queue.Empty:
                return
            for attempt in range(20):
                try:
                    r = requests.get(URL, params={'fileId': p['id'], 'traceId': str(uuid.uuid4())},
                                     headers={**HDR, 'Range': f'bytes={a}-{b}'}, stream=True, timeout=(60, 180))
                    if r.status_code != 206 or int(r.headers['Content-Range'].split('/')[0].split()[1].split('-')[0]) != a:
                        raise IOError(f'status {r.status_code} {r.headers.get("Content-Range")}')
                    f = f_cache.get(p['out']) or f_cache.setdefault(p['out'], open(p['out'], 'r+b'))
                    pos = p['out_offset'] + (a - p['start'])
                    n = 0
                    for chunk in r.iter_content(1 << 20):
                        f.seek(pos + n); f.write(chunk); n += len(chunk)
                        with lock:
                            got[0] += len(chunk)
                    if n != b - a + 1:
                        raise IOError(f'short read {n} of {b - a + 1}')
                    f.flush()
                    with lock:
                        with open(done_path, 'a') as d:
                            d.write(f"{p['id']} {a} {b}\n")
                    break
                except Exception as e:  # noqa: BLE001 - retry any network failure
                    with lock:
                        err[0] += 1
                        print(f'retry {attempt} piece {a}-{b}: {e}', flush=True)
                    time.sleep(5 + 5 * min(attempt, 6) + random.uniform(0, 10))
            else:
                print(f'FAILED piece {p["id"]} {a}-{b}', flush=True)

    ths = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(conn)]
    for t in ths:
        t.start()
    last = 0
    while any(t.is_alive() for t in ths):
        time.sleep(2)
        if time.time() - last > 60:
            last = time.time()
            el = time.time() - t0
            print(f'{got[0] / 2**30:.2f}/{total / 2**30:.2f} GiB  {got[0] / el / 2**20:.2f} MiB/s  '
                  f'{len(ths)} conn  retries {err[0]}', flush=True)
    print(f'DONE {got[0] / 2**30:.2f} GiB in {(time.time() - t0) / 60:.1f} min, retries {err[0]}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
