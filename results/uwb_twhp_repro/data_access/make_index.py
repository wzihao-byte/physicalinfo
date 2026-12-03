"""Build the file index of the 27-volume UWB-TWHP 7z without downloading the volumes.

1. range-fetch the 32-byte 7z start header of UWB-TWHP.7z.001 -> offset/size of the end header
2. range-fetch the end header and its packed stream from the last volume (~39 KB)
3. write both into a sparse stand-in file of the full archive size and list it with 7-Zip (-slt)
4. parse the listing into index.json: every file's path, size, CRC32 and solid block; every block's packed
   start/end (blocks are stored back to back after the start header)

The same sparse stand-in later receives the downloaded byte ranges (rangefetch.py, out_offset = global offset).

usage: python -I make_index.py <scidb_filelist.json> <out_dir> [<7z.exe>]
"""
import os
import re
import sys
import json
import struct
import subprocess
import uuid
import collections
import requests

VOL = 21474836480
HDR = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.scidb.cn/'}


def get_range(file_id, a, b):
    r = requests.get('https://china.scidb.cn/download', params={'fileId': file_id, 'traceId': str(uuid.uuid4())},
                     headers={**HDR, 'Range': f'bytes={a}-{b}'}, timeout=(60, 300))
    assert r.status_code == 206, r.status_code
    return r.content


def main(filelist, out_dir, sevenzip=r'C:\Program Files\7-Zip\7z.exe'):
    files = json.load(open(filelist, encoding='utf-8'))['data']
    vols = sorted((f for f in files if re.match(r'UWB-TWHP\.7z\.\d{3}$', f['fileName'])), key=lambda f: f['fileName'])
    total = sum(f['size'] for f in vols)
    head = get_range(vols[0]['id'], 0, 31)
    _, nh_off, nh_size, _ = struct.unpack('<IQQI', head[8:32])
    end = 32 + nh_off + nh_size
    start = 32 + nh_off - 64 * 1024                    # the packed (encoded) header sits just before; 64 KiB is ample
    last_base = (len(vols) - 1) * VOL
    assert start >= last_base, 'header region spans volumes; widen the logic'
    tail = get_range(vols[-1]['id'], start - last_base, end - 1 - last_base)
    os.makedirs(out_dir, exist_ok=True)
    virt = os.path.join(out_dir, 'virt.7z')
    if os.path.exists(virt):
        sys.exit(f'{virt} exists (it may already hold downloaded ranges); use a new out_dir')
    open(virt, 'wb').close()
    subprocess.run(['fsutil', 'sparse', 'setflag', virt], check=True, capture_output=True)
    with open(virt, 'r+b') as f:
        f.write(head); f.seek(start); f.write(tail); f.truncate(total)
    lst = subprocess.run([sevenzip, 'l', '-slt', virt], capture_output=True, text=True, encoding='utf-8',
                         errors='replace').stdout
    open(os.path.join(out_dir, 'list_slt.txt'), 'w', encoding='utf-8').write(lst)
    recs = [dict(re.findall(r'^(\w[\w ]*?) = (.*)$', b, re.M)) for b in lst.split('\n\n')]
    recs = [r for r in recs if r.get('Block', '') != '' and 'Path' in r]
    blocks = collections.OrderedDict()
    for r in recs:
        b = int(r['Block']); v = blocks.setdefault(b, dict(n=0, unp=0, packed=None, first=r['Path']))
        v['n'] += 1; v['unp'] += int(r['Size'])
        if r['Packed Size']:
            v['packed'] = int(r['Packed Size'])
    pos = 32
    for v in blocks.values():
        v['start'] = pos; pos += v['packed']; v['end'] = pos
    json.dump(dict(files=[dict(path=r['Path'], size=int(r['Size']), block=int(r['Block']), crc=r['CRC']) for r in recs],
                   blocks={str(k): v for k, v in blocks.items()}), open(os.path.join(out_dir, 'index.json'), 'w'))
    print(f'{len(recs)} files in {len(blocks)} solid blocks; packed data ends at {pos}')


if __name__ == '__main__':
    main(*sys.argv[1:])
