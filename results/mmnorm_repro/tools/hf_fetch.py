"""Download files of a HF dataset listing (JSON from the tree API) with resume and size check."""
import json, os, sys, time, urllib.request
listing, repo, out, exclude = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
files = [x for x in json.load(open(listing)) if x['type'] == 'file']
files = [x for x in files if not any(e in x['path'] for e in exclude)]
total = sum(x['size'] for x in files)
print(f'{len(files)} files, {total/1e9:.2f} GB', flush=True)
done = 0
t0 = time.time()
for i, x in enumerate(files):
    dst = os.path.join(out, x['path'])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    have = os.path.getsize(dst) if os.path.exists(dst) else 0
    if have == x['size']:
        done += x['size']; continue
    url = f'https://huggingface.co/datasets/{repo}/resolve/main/{x["path"]}'
    for attempt in range(5):
        try:
            have = os.path.getsize(dst) if os.path.exists(dst) else 0
            req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, 'ab' if have else 'wb') as f:
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b)
            if os.path.getsize(dst) == x['size']: break
        except Exception as e:
            print('retry', x['path'], e, flush=True); time.sleep(5)
    assert os.path.getsize(dst) == x['size'], f'size mismatch {dst}'
    done += x['size']
    if i % 10 == 0:
        el = time.time() - t0
        print(f'[{i+1}/{len(files)}] {done/1e9:.2f}/{total/1e9:.2f} GB  {done/1e6/max(el,1):.1f} MB/s', flush=True)
print('DONE', flush=True)
