"""Extract selected files from the UWB-TWHP solid 7z archive without the full volumes.

The archive is LZMA2:26 solid (33 blocks of ~16 GiB). 7-Zip's multithreaded LZMA2 encoder restarts the
dictionary every 256 MiB of unpacked data, so decoding can start at such a reset chunk: the packed
position comes from scanning a downloaded window (lz2scan.py), the unpacked position is k * 256 MiB.
Every extracted file is checked against the CRC32 stored in the archive header, which also confirms
the assumed unpacked position.

Packed bytes are read from a sparse stand-in archive (virt.7z) into which rangefetch.py wrote the
downloaded byte ranges at their global offsets.

usage: python -I lz2extract.py <virt.7z> <index.json> <out_root> <group>   (group: A or BC)
"""
import json
import lzma
import ntpath
import os
import re
import sys
import zlib
import collections

SUB = 256 << 20
# (block, packed abs offset of a dictionary-reset chunk, unpacked offset in block)
GROUPS = {
    'A': [(1, 20595403884, 13 * SUB)],                  # N1_H1 *_test.mat
    'BC': [(7, 133410853826, 53 * SUB), (8, None, 0)],  # N1_H1 *_train.mat
}
PATTERN = {'A': r'^N1_H1_A\d_C\d+_test\.mat$', 'BC': r'^N1_H1_A\d_C\d+_train\.mat$'}


def main(virt, index, out_root, group):
    ix = json.load(open(index))
    blocks = ix['blocks']
    off = collections.defaultdict(int)
    targets = collections.defaultdict(list)
    for f in ix['files']:
        b = f['block']; name = ntpath.basename(f['path'])
        if re.match(PATTERN[group], name):
            targets[b].append(dict(name=name, rel=f['path'].replace('\\', os.sep), off=off[b],
                                   size=f['size'], crc=int(f['crc'], 16)))
        off[b] += f['size']
    report = []
    src = open(virt, 'rb')
    for b, pabs, u0 in GROUPS[group]:
        B = blocks[str(b)]
        if pabs is None:
            pabs = B['start']
        tl = sorted(targets[b], key=lambda t: t['off'])
        if not tl:
            continue
        last_end = tl[-1]['off'] + tl[-1]['size']
        assert tl[0]['off'] >= u0
        dec = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'dict_size': 1 << 26}])
        src.seek(pabs); pos = pabs; u = u0
        open_t = {}
        ti = 0

        def consume(out):
            nonlocal u, ti
            n = len(out)
            for t in tl[ti:]:
                a, e = t['off'], t['off'] + t['size']
                if a >= u + n:
                    break
                if e <= u:
                    continue
                s0, s1 = max(a, u) - u, min(e, u + n) - u
                if t['name'] not in open_t:
                    path = os.path.join(out_root, t['rel'])
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    open_t[t['name']] = [open(path + '.part', 'wb'), 0]
                h = open_t[t['name']]
                h[0].write(out[s0:s1]); h[1] = zlib.crc32(out[s0:s1], h[1])
                if u + s1 == e:
                    h[0].close()
                    path = os.path.join(out_root, t['rel'])
                    ok = h[1] == t['crc']
                    if ok:
                        os.replace(path + '.part', path)
                    report.append(dict(name=t['name'], size=t['size'], crc_ok=ok))
                    print(f"{t['name']} {'OK' if ok else 'CRC MISMATCH'}", flush=True)
                    del open_t[t['name']]
            u += n
            while ti < len(tl) and tl[ti]['off'] + tl[ti]['size'] <= u:
                ti += 1

        while u < last_end:
            if dec.needs_input:
                buf = src.read(min(8 << 20, B['end'] - pos))
                if not buf:
                    raise RuntimeError(f'packed data ended at {pos} before unpacked {last_end} (block {b})')
                pos += len(buf)
            else:
                buf = b''
            out = dec.decompress(buf, max_length=64 << 20)
            if out:
                consume(out)
            if dec.eof:
                break
        if u < last_end:
            raise RuntimeError(f'stream ended at unpacked {u} < {last_end} in block {b}; missing download?')
        print(f'block {b}: decoded to unpacked {u}, read packed up to {pos}', flush=True)
    json.dump(report, open(os.path.join(out_root, f'extract_{group}.json'), 'w'), indent=1)
    bad = [r for r in report if not r['crc_ok']]
    print(f'{len(report)} files, {len(bad)} CRC mismatches')


if __name__ == '__main__':
    main(*sys.argv[1:5])
