"""Find LZMA2 chunk chains in a byte window and report dictionary-reset chunks.
usage: python -I lz2scan.py <window.bin> <window_abs_start>"""
import sys
def chain(b, p, need=25):
    out=[]; i=p
    while i < len(b)-6:
        c=b[i]
        if c in (1,2):
            u=(b[i+1]<<8|b[i+2])+1; pk=u; h=3
        elif c>=0x80:
            u=((c&0x1f)<<16|b[i+1]<<8|b[i+2])+1; pk=(b[i+3]<<8|b[i+4])+1; h=6 if c>=0xC0 else 5
            if c>=0xC0 and b[i+5]>=225: return None
        else:
            return out if len(out)>=need else None
        out.append((i,c,u,pk)); i+=h+pk
    return out if len(out)>=need else None
if __name__=='__main__':
    b=open(sys.argv[1],'rb').read(); base=int(sys.argv[2])
    for p in range(0, min(len(b), 200000)):
        ch=chain(b,p)
        if ch:
            print('chain at', base+p, 'len', len(ch))
            for (i,c,u,pk) in ch:
                if c==1 or c>=0xE0: print('  RESET at abs', base+i, 'ctrl %02x'%c, 'unp', u, 'pk', pk)
            kinds={}
            for (i,c,u,pk) in ch: kinds[c>>5 if c>=0x80 else -c]=kinds.get(c>>5 if c>=0x80 else -c,0)+1
            print('  kinds', kinds, 'end', base+ch[-1][0])
            break
