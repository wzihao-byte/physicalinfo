"""Print download coverage per part of a rangefetch job; exit 0 when all named parts are complete.
usage: python -I cover.py <job.json> [part-name ...]"""
import json, sys
j = json.load(open(sys.argv[1])); want = sys.argv[2:]
done = {}
for l in open(sys.argv[1] + '.done'):
    i, a, b = l.split(); done.setdefault(i, []).append((int(a), int(b)))
ok = True
for p in j['parts']:
    name = p.get('vol', 'background')
    iv = sorted(done.get(p['id'], [])); cov = 0; cur = p['start']
    for a, b in iv:
        lo = max(a, cur); hi = min(b, p['end'])
        if hi >= lo:
            cov += hi - lo + 1; cur = hi + 1
    pct = 100 * cov / (p['end'] - p['start'] + 1)
    print(name, '%.1f%%' % pct)
    if name in want and pct < 100:
        ok = False
sys.exit(0 if ok else 1)
