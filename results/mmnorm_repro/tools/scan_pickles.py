"""List every GLOBAL/STACK_GLOBAL import referenced by pickle files (and pickled objects inside .npz) without loading them."""
import pickletools, sys, os, zipfile, io, collections
SAFE_PREFIX = ('numpy', 'collections', 'builtins', '_codecs', 'copyreg', 'datetime')
def globals_in(stream):
    out = set(); strings = []
    for op, arg, pos in pickletools.genops(stream):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE', 'BINUNICODE8'):
            strings.append(arg)
        elif op.name == 'GLOBAL':
            out.add(arg.replace(' ', '.'))
        elif op.name == 'STACK_GLOBAL':
            out.add(f'{strings[-2]}.{strings[-1]}')
    return out
summary = collections.defaultdict(set)
for root in sys.argv[1:]:
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            try:
                if f.endswith('.pkl'):
                    with open(p, 'rb') as fh: g = globals_in(fh)
                elif f.endswith('.npz'):
                    g = set()
                    with zipfile.ZipFile(p) as z:
                        for n in z.namelist():
                            with z.open(n) as fh:
                                head = fh.read(10)
                                if head[:6] != b'\x93NUMPY': continue
                                # parse header to find object dtype
                                major = head[6]; hl = int.from_bytes(head[8:10], 'little') if major == 1 else None
                                if hl is None: continue
                                hdr = fh.read(hl).decode('latin1')
                                if "'|O'" in hdr: g |= globals_in(fh)
                else: continue
            except Exception as e:
                g = {f'PARSE_ERROR:{e}'}
            for x in g: summary[x].add(p)
bad = {k: v for k, v in summary.items() if not k.startswith(SAFE_PREFIX)}
for k in sorted(summary): print(('UNSAFE ' if k in bad else 'ok     ') + k, len(summary[k]))
print('UNSAFE COUNT', len(bad))
