"""Lucia's independently verified baked diffuse path. No shared-mask or shader edits.
BC7 RGB endpoint editing preserves the original alpha, partitions and indices.
"""
import colorsys, hashlib, math, struct, zlib
import numpy as np

REL='data/ttdb/peds/ttdb_peds_0_3.ttpf'
HASH=0x429453b7a2eb9980
LEVELS={6063:[(512,512,12,0)],6062:[(256,256,12,0)],6061:[(128,128,12,0)],6060:[(64,64,12,4096),(32,32,10,2048),(16,16,8,1536),(8,8,8,1280),(4,4,4,1024)]}
FIELDS={0:(5,6,4,0),1:(8,4,6,0),2:(9,6,5,0),3:(10,4,7,0),4:(8,2,5,6),5:(8,2,7,8),6:(7,2,7,7),7:(14,4,5,5)}
LUMA=(.299,.587,.114)
REF=.319

def color(cfg):
    rgb=np.asarray(cfg.get('iris_rgb',[68,132,204]),dtype=float)
    sat=float(cfg.get('saturation',1));bright=float(cfg.get('brightness',1))
    if rgb.shape!=(3,) or not np.isfinite(rgb).all() or not math.isfinite(sat) or not math.isfinite(bright):raise ValueError('Invalid iris color settings')
    h,s,v=colorsys.rgb_to_hsv(*np.clip(rgb/255,0,1))
    return np.asarray(colorsys.hsv_to_rgb(h,np.clip(s*sat,0,1),np.clip(v*bright,0,1)))

def ramp(a,lo,hi):
    t=np.clip((a-lo)/(hi-lo),0,1);return t*t*(3-2*t)

def weights(rgba):
    h,w=rgba.shape[:2]; yy,xx=np.mgrid[:h,:w]
    rad=np.hypot((xx+.5)/w-.5,(yy+.5)/h-.5)
    # Original Lucia iris is approximately r=.20, pupil r=.067.
    return ramp(rad,.066,.086)*(1-ramp(rad,.185,.213))*ramp(rgba[:,:,3]/255.,.015,.16)

def preview(rgba,cfg):
    if not cfg or not cfg.get('enabled',False):return rgba
    out=rgba.copy();rgb=rgba[:,:,:3]/255.; lum=rgb@LUMA
    m=weights(rgba)*ramp(lum,.10,.20)
    goal=np.clip(lum[:,:,None]/REF*color(cfg),0,1)
    out[:,:,:3]=np.rint(np.clip(rgb*(1-m[:,:,None])+goal*m[:,:,None],0,1)*255).astype(np.uint8)
    return out

def _expand(q,bits):
    return ((q<<(8-bits))|(q>>(2*bits-8)))/255.

def _endpoint_block(block,weight,target,step=1):
    if weight<=0:return block
    v=int.from_bytes(block,'little');mode=(v&-v).bit_length()-1
    if mode not in FIELDS:raise RuntimeError('Invalid BC7 block')
    pos,n,rb,ab=FIELDS[mode];rot=(v>>(mode+1))&3 if mode in (4,5) else 0
    channels=[3 if rot and c==rot-1 else c for c in range(3)]
    bits=[ab if c==3 else rb for c in channels]; starts=[pos+c*n*rb for c in channels]
    pstart=pos+n*(3*rb+ab); hasp=mode in (0,1,3,6,7)
    # Preserve p-bits even when shared with alpha. Quantize only RGB endpoint fields.
    for e in range(n):
        p=(v>>(pstart+(e//2 if mode==1 else e)))&1 if hasp else 0
        qs=[(v>>(st+e*b))&((1<<b)-1) for st,b in zip(starts,bits)]
        rgb=[_expand((q<<1)|p,b+1) if hasp else _expand(q,b) for q,b in zip(qs,bits)]
        lum=sum(x*y for x,y in zip(rgb,LUMA)); t=max(0,min(1,(lum-.10)/.10));mix=weight*t*t*(3-2*t)
        if mix==0:continue
        for c,(q,st,b) in enumerate(zip(qs,starts,bits)):
            value=rgb[c]*(1-mix)+min(1,lum/REF*target[c])*mix
            # Nearest representable endpoint; optional mild RGB-only quantization to fit slot.
            maximum=(1<<b)-1
            qn=round((value*((1<<(b+int(hasp)))-1)-p)/(2 if hasp else 1)) if hasp else round(value*maximum)
            if step>1:qn=round(qn/step)*step
            qn=max(0,min(maximum,qn)); shift=st+e*b
            v=(v&~(maximum<<shift))|(qn<<shift)
    return v.to_bytes(16,'little')

def change(raw,levels,cfg,gi,step=1):
    out=bytearray(raw);target=color(cfg); stats=[]
    for w,h,blk,off in levels:
        n=w//4*h//4*16
        span=len(gi.swizzle_gfx10(bytes(n),w//4,h//4,16,0,blk)) if blk>=8 else n
        old=raw[off:off+span]
        if len(old)!=span:raise RuntimeError('Unexpected Lucia mip range')
        lin=gi.unswizzle_gfx10(old,w//4,h//4,16,0,blk) if blk>=8 else old
        a=gi._decode_bc7_rgba(lin,w,h)
        weight=weights(a).reshape(h//4,4,w//4,4).mean(axis=(1,3)).ravel()
        new=b''.join(_endpoint_block(lin[i*16:i*16+16],float(m),target,step) for i,m in enumerate(weight))
        b=gi._decode_bc7_rgba(new,w,h)
        if not np.array_equal(a[:,:,3],b[:,:,3]):raise RuntimeError(f'{w}x{h}: alpha preservation failed')
        unchanged=np.repeat(np.repeat((weight==0).reshape(h//4,w//4),4,axis=0),4,axis=1)
        if not np.array_equal(a[unchanged],b[unchanged]):raise RuntimeError('Outside-iris block changed')
        if blk>=8:
            sw=gi.swizzle_gfx10(new,w//4,h//4,16,0,blk)
            mask=gi.swizzle_gfx10(bytes([255])*len(new),w//4,h//4,16,0,blk)
            new_sw=np.where(np.frombuffer(mask,np.uint8),np.frombuffer(sw,np.uint8),np.frombuffer(old,np.uint8)).tobytes()
            if gi.unswizzle_gfx10(new_sw,w//4,h//4,16,0,blk)!=new:raise RuntimeError('Swizzle roundtrip failed')
        else:new_sw=new
        out[off:off+span]=new_sw
        stats.append(dict(size=w,changed_blocks=int(np.count_nonzero(np.any(np.frombuffer(lin,np.uint8).reshape(-1,16)!=np.frombuffer(new,np.uint8).reshape(-1,16),axis=1))),alpha_exact=True))
    return bytes(out),stats

def _read(f,off,n):
    f.seek(off);data=f.read(n)
    if len(data)!=n:raise RuntimeError('Short Lucia eye archive read')
    return data

def prepare(g,manifest,cfg,gi,log):
    """Preflight all four chunks. Re-use stock backups, never recolor live modified pixels."""
    patches=[];slices=[];expected=[];report=[]
    existing={(x['rel'],x['off'],x['length']) for x in manifest['slices']}
    # All four stock pairs must be present or all four must be captured together.
    with (g/REL).open('rb') as f:
        stock_pairs=[]
        for ci in LEVELS:
            off,slot,*_=gi._read_ttpf_chunk_info(f,ci)
            stock_pairs.extend([(REL,0x18+ci*8,8) in existing,(REL,off,slot) in existing])
        if any(stock_pairs) and not all(stock_pairs):raise RuntimeError('Incomplete Lucia eye backup; restore all original chunks before continuing')
        f.seek(0)
        if struct.pack('<Q',HASH) not in f.read(0x200000):raise RuntimeError('Lucia eye texture hash not found; unsupported archive')
        for ci,levels in LEVELS.items():
            off,slot,*_=gi._read_ttpf_chunk_info(f,ci);hoff=0x18+ci*8
            if slot<=0 or slot>1024*1024:raise RuntimeError('Invalid Lucia eye slot')
            h,d=_read(f,hoff,8),_read(f,off,slot)
            pair=[(REL,hoff,8),(REL,off,slot)]; found=[x in existing for x in pair]
            if any(found) and not all(found):raise RuntimeError(f'Lucia eye {ci}: incomplete stock backup')
            if all(found):
                bh=gi._eye_stock_bytes(g,manifest,REL,hoff,8);bd=gi._eye_stock_bytes(g,manifest,REL,off,slot)
            else:
                # On a fresh install these are the user's original game slices.
                bh,bd=h,d
                slices.extend([(REL,hoff,8,f'lucia_eye_diffuse_{ci}_hdr'),(REL,off,slot,f'lucia_eye_diffuse_{ci}_data')])
            lo,hi=struct.unpack('<II',bh);l2,h2=struct.unpack('<II',h)
            if lo!=l2 or hi&0xfffff!=h2&0xfffff:raise RuntimeError('Lucia eye archive layout mismatch')
            raw=gi._eye_unpack_slot(bh,bd);live=gi._eye_unpack_slot(h,d)
            if len(raw)!=len(live):raise RuntimeError('Lucia eye decoded size mismatch')
            if ci==6063 and not all(found):
                # Reject obvious previous cyan/other recolors instead of adopting them as stock.
                img=gi._decode_bc7_rgba(gi.unswizzle_gfx10(raw,128,128,16,0,12),512,512)
                yy,xx=np.mgrid[:512,:512];r=np.hypot((xx+.5)/512-.5,(yy+.5)/512-.5);mean=img[(r>.09)&(r<.17),:3].mean(0)
                if not (mean[0]>mean[1]>mean[2] and 65<mean[0]<135 and 35<mean[2]<85):raise RuntimeError('Lucia original brown diffuse not recognized; restore original game data before making a new stock backup')
            stats=[];step=1
            if not cfg.get('enabled',False):nh,nd=bh,bd
            else:
                for step in (1,2,4):
                    mod,stats=change(raw,levels,cfg,gi,step)
                    comp=min((gi.deflate.zlib_compress(mod,12),zlib.compress(mod,9)),key=len)
                    if len(comp)>slot and step==1:
                        try:
                            import zopfli.zlib as zz
                            comp=min(comp,zz.compress(mod,numiterations=8),key=len)
                        except ImportError:pass
                    if len(comp)<=slot:
                        nh,nd=gi._eye_pack_slot(mod,slot,lo,hi,comp);break
                else:raise RuntimeError(f'Lucia eye chunk {ci} cannot fit original slot; no eye writes made. Try another color.')
            for pos,before,after in ((hoff,h,nh),(off,d,nd)):
                expected.append((REL,pos,before))
                if before!=after:patches.append((REL,pos,after))
            report.append(dict(chunk=ci,slot=slot,endpoint_quantization=step,mips=stats,stock_sha256=hashlib.sha256(raw).hexdigest()))
            log(f'Lucia eye chunk {ci}: prepared, RGB endpoint step {step}')
    return patches,slices,expected,report

def verify_before(g,expected):
    for rel,off,old in expected:
        with (g/rel).open('rb') as f:
            if _read(f,off,len(old))!=old:raise RuntimeError('Lucia eye data changed during preparation; refusing to overwrite')
