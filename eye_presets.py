"""Persistent authored eye colour injection for the verified Series X data.rpf.
No shader, texture, or memory patch. Jason preset 116 is in-game confirmed.
"""
import colorsys, hashlib, json, math, os, struct, zlib, csv, subprocess
from pathlib import Path

SOURCE_OFFSET = 0x1b894000
SOURCE_LENGTH = 0x5e000
BLOCK_REL = 0x92d0
BLOCK_OFFSET = SOURCE_OFFSET + BLOCK_REL
SIZE = 7444
ROW_OFFSET = 0xe5b0
SOURCE_SHA = 'b8ae5e4d0b95570c1e2589d4e4e7197421fb6e46006b839ba0e6e1b6b8e606bc'
STOCK_SHA = 'ea5027b6e9a34289aa43ac510bdf398c0b86ac21f59e4260d8785f948db6eedd'
PRESETS = {'jason': (116, 0xa1c395d3, ROW_OFFSET)}
TAG = 'eye_preset_library_stock'
BACKUP_NAME = 'eye_preset_116_original_zlib.bin'

def sha(b): return hashlib.sha256(b).hexdigest()

def require_game_closed():
    if os.name == 'nt':
        out = subprocess.check_output(['tasklist','/FO','CSV','/NH'], text=True, errors='replace', creationflags=0x08000000)
        for row in csv.reader(out.splitlines()):
            if row and row[0].lower() in ('larp.exe','game_scarlett_master.exe'):
                raise RuntimeError('Close GTA VI / Larp before editing or restoring eye presets.')

def decode(block):
    if len(block) != SIZE: raise RuntimeError('Wrong eye preset block size')
    obj = zlib.decompressobj(); raw = obj.decompress(block) + obj.flush()
    if not obj.eof or obj.unused_data or obj.unconsumed_tail or len(raw) != 65536:
        raise RuntimeError('Invalid exact-length eye preset stream')
    if struct.unpack_from('<I',raw,ROW_OFFSET)[0] != PRESETS['jason'][1]:
        raise RuntimeError('Unexpected Jason preset hash')
    return raw

# Read the final DEFLATE block position and end-of-block bit, preserving the
# compressor's original data. Empty blocks add length without adding output.
class Bits:
    def __init__(self,b): self.b=b; self.p=0
    def take(self,n):
        if self.p+n > len(self.b)*8: raise ValueError('Truncated DEFLATE')
        i=self.p//8; k=self.p%8; self.p+=n
        return (int.from_bytes(self.b[i:i+((k+n+7)//8)],'little')>>k)&((1<<n)-1)

def tree(lens):
    counts=[0]*16; nxt=[0]*16
    for n in lens:
        if n: counts[n]+=1
    for n in range(1,16): nxt[n]=(nxt[n-1]+counts[n-1])<<1
    d={}
    for s,n in enumerate(lens):
        if n: d[(n,nxt[n])]=s; nxt[n]+=1
    return d

def symbol(r,t):
    code=0
    for n in range(1,16):
        code=(code<<1)|r.take(1)
        if (n,code) in t: return t[n,code]
    raise ValueError('Invalid Huffman symbol')

def final_block(data):
    r=Bits(data)
    while True:
        start=r.p; final=r.take(1); typ=r.take(2)
        if typ==0:
            r.p=(r.p+7)//8*8; n=r.take(16); nn=r.take(16)
            if n^nn!=65535: raise ValueError('Stored block length mismatch')
            r.p+=n*8
        elif typ in (1,2):
            if typ==1:
                lt=tree([8]*144+[9]*112+[7]*24+[8]*8); dt=tree([5]*32)
            else:
                nl=r.take(5)+257; nd=r.take(5)+1; nc=r.take(4)+4
                cl=[0]*19
                for i in [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15][:nc]: cl[i]=r.take(3)
                ct=tree(cl); lengths=[]
                while len(lengths)<nl+nd:
                    s=symbol(r,ct)
                    if s<16: lengths.append(s)
                    elif s==16: lengths.extend([lengths[-1]]*(r.take(2)+3))
                    elif s==17: lengths.extend([0]*(r.take(3)+3))
                    else: lengths.extend([0]*(r.take(7)+11))
                if len(lengths)!=nl+nd: raise ValueError('Invalid code lengths')
                lt=tree(lengths[:nl]); dt=tree(lengths[nl:])
            while True:
                s=symbol(r,lt)
                if s<256: continue
                if s==256: break
                if s>285: raise ValueError('Invalid length')
                extra=0 if s<265 or s==285 else (s-261)//4
                r.take(extra); d=symbol(r,dt)
                if d>29: raise ValueError('Invalid distance')
                r.take(0 if d<4 else d//2-1)
        else: raise ValueError('Invalid block type')
        if final: return start,r.p

def exact_size(comp, raw, size=SIZE):
    if len(comp)==size: return comp if zlib.decompress(comp)==raw else None
    if len(comp)>size: return None
    body=comp[2:-4]; start,end=final_block(body); target=(size-6)*8
    # Search short sequences of empty fixed and stored blocks. A fixed block
    # costs 10 bits; stored aligns to byte boundary and costs another 32 bits.
    # A single stored block plus fixed blocks covers the remaining residue.
    for before in range(9):
        for stored in (0,1,2):
            p=end+10*before
            for _ in range(stored): p=((p+3+7)//8)*8+32
            after=max(0,(target-p)//10)
            for n in range(max(0,after-2),after+2):
                if before+stored+n==0 or not target-7<=p+10*n<=target: continue
                buf=bytearray(body[:(end+7)//8]); buf[start//8]&=~(1<<(start%8)); pos=end
                if end%8: buf[-1]&=(1<<(end%8))-1
                def put(v,k):
                    nonlocal pos
                    for j in range(k):
                        if pos//8==len(buf): buf.append(0)
                        if (v>>j)&1: buf[pos//8]|=1<<(pos%8)
                        pos+=1
                seq=['fixed']*before+['stored']*stored+['fixed']*n
                for i,typ in enumerate(seq):
                    put(int(i==len(seq)-1),1)
                    if typ=='fixed': put(1,2);put(0,7) # EOB 256
                    else:
                        put(0,2);put(0,(-pos)%8);put(0,16);put(65535,16)
                result=comp[:2]+bytes(buf)+comp[-4:]
                if len(result)==size and decode(result)==raw: return result
    return None

def compress_exact(raw):
    import deflate
    for level in (12,11,10):
        c=deflate.zlib_compress(raw,level)
        out=exact_size(c,raw)
        if out is not None:return out
    try:
        import zopfli.zlib
    except ImportError as e:
        raise RuntimeError('Eye preset needs stronger compression. Install zopfli in Jasonifier’s Python environment and retry; no eye bytes written.') from e
    for iterations in (5,15,30):
        out=exact_size(zopfli.zlib.compress(raw,numiterations=iterations),raw)
        if out is not None:return out
    raise RuntimeError('Eye preset cannot fit its original compressed allocation; no eye bytes written.')

def target_colors(cfg):
    """Picker RGB is display-space; preserve original ramp value ratios."""
    rgb=cfg.get('iris_rgb',[68,132,204]); sat=float(cfg.get('saturation',1)); bright=float(cfg.get('brightness',1))
    if len(rgb)!=3 or not all(math.isfinite(float(c)) and 0<=float(c)<=255 for c in rgb) or not math.isfinite(sat) or not math.isfinite(bright):
        raise ValueError('Invalid eye colour settings')
    h,s,v=colorsys.rgb_to_hsv(*(float(c)/255 for c in rgb))
    s=min(1,max(0,s*sat)); v=min(1,max(0,v*bright))
    # Center the ramp around chosen value, retaining the stock relative tonal variation.
    vals=(167,209,179); ref=sum(vals)/3
    return [(int(round(h*255))&255,int(round(s*255)),max(0,min(255,round(v*255*a/ref)))) for a in vals]

def modified_raw(stock,cfg):
    if not cfg or not cfg.get('enabled',False): return stock
    out=bytearray(stock)
    for i,(h,s,v) in enumerate(target_colors(cfg)):
        out[ROW_OFFSET+8+i*4:ROW_OFFSET+11+i*4]=bytes((h,s,v))
    return bytes(out)

def read_state(game):
    path=Path(game)/'data.rpf'; backup=Path(game)/'Jasonifier_Backup'/BACKUP_NAME
    with path.open('rb') as f: f.seek(SOURCE_OFFSET); source=f.read(SOURCE_LENGTH)
    if len(source)!=SOURCE_LENGTH: raise RuntimeError('Incomplete eye preset archive range')
    live=source[BLOCK_REL:BLOCK_REL+SIZE]
    if sha(live)==STOCK_SHA: stock=live
    elif backup.is_file(): stock=backup.read_bytes()
    else: raise RuntimeError('Eye preset is modified and its verified stock backup is missing. Restore the original probe before continuing.')
    if sha(stock)!=STOCK_SHA: raise RuntimeError('Eye preset stock backup hash mismatch')
    if sha(source[:BLOCK_REL]+stock+source[BLOCK_REL+SIZE:])!=SOURCE_SHA:
        raise RuntimeError('Unsupported data.rpf version or other changes in eye library range; no writes made.')
    old=decode(stock); current=decode(live)
    allowed={ROW_OFFSET+8+i*4+j for i in range(3) for j in range(3)}
    if any(a!=b and i not in allowed for i,(a,b) in enumerate(zip(old,current))):
        raise RuntimeError('Other eye library fields have changed; refusing to overwrite them.')
    return live,stock,old

def prepare(game,char,cfg):
    require_game_closed()
    if char not in PRESETS: raise RuntimeError('Lucia eye preset not verified; in-game injection disabled for her.')
    live,stock,raw=read_state(game)
    wanted=modified_raw(raw,cfg)
    new=stock if wanted==raw else (live if decode(live)==wanted else compress_exact(wanted))
    if decode(new)!=wanted: raise RuntimeError('Eye preset compression roundtrip failed')
    return live,stock,new

def register_backup(game,manifest,stock):
    bdir=Path(game)/'Jasonifier_Backup'; bdir.mkdir(parents=True,exist_ok=True)
    p=bdir/BACKUP_NAME
    if not p.exists():
        with p.open('xb') as f:f.write(stock);f.flush();os.fsync(f.fileno())
    if p.read_bytes()!=stock or sha(stock)!=STOCK_SHA: raise RuntimeError('Invalid original eye preset backup')
    for s in manifest['slices']:
        if s['rel']=='data.rpf' and s['off']==BLOCK_OFFSET:
            if s['length']!=SIZE or s['sha256']!=STOCK_SHA or (bdir/s['file']).read_bytes()!=stock:
                raise RuntimeError('Conflicting eye preset manifest entry')
            return
    manifest['slices'].append(dict(rel='data.rpf',off=BLOCK_OFFSET,length=SIZE,tag=TAG,file=BACKUP_NAME,sha256=STOCK_SHA))
    tmp=bdir/'manifest.eye.tmp'; tmp.write_text(json.dumps(manifest,indent=2),'utf-8'); os.replace(tmp,bdir/'manifest.json')
