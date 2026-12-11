import struct, sys, re, glob
def sections(path):
    b = open(path,'rb').read()
    if b[:4] != b'\x7fELF': return {}
    shoff = struct.unpack_from('<Q', b, 0x28)[0]; shentsize, shnum, shstrndx = struct.unpack_from('<HHH', b, 0x3A)
    hdr = [struct.unpack_from('<IIQQQQIIQQ', b, shoff + i*shentsize) for i in range(shnum)]
    so = hdr[shstrndx][4]
    return {b[so+h[0]: b.index(b'\0', so+h[0])].decode(): b[h[4]:h[4]+h[5]] for h in hdr}
print(f"{'kernel':78s} spill private scratch  grf   slm")
for f in sorted(glob.glob(sys.argv[1])):
    zi = sections(f).get('.ze_info', b'').decode(errors='replace')
    for blk in re.split(r'\n  - name:\s*', zi)[1:]:
        name = blk.split('\n',1)[0].strip()
        if len(sys.argv) > 2 and not re.search(sys.argv[2], name): continue
        mem = {'spill':0,'private_space':0,'scratch':0}
        for m in re.finditer(r'- type:\s*(\w+)\s*\n\s*usage:\s*(\w+)\s*\n\s*size:\s*(\d+)', blk):
            mem[m.group(2) if m.group(2) in mem else m.group(1)] = mem.get(m.group(2),0) + int(m.group(3))
        grf = re.search(r'grf_count:\s*(\d+)', blk); slm = re.search(r'slm_size:\s*(\d+)', blk)
        pmb = 'per_thread_memory_buffers' in blk
        print(f"{name[:78]:78s} {mem['spill']:5d} {mem['private_space']:7d} {mem['scratch']:7d} {int(grf.group(1)) if grf else 0:4d} {int(slm.group(1)) if slm else 0:6d}{'  PTMB!' if pmb else ''}")
