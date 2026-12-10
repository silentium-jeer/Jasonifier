import io
import copy
import base64
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from scipy.ndimage import distance_transform_edt

from mesh import GLB, F32, unit, camera, raster, interp, sample
from wrap import ramp, psr_inverse, morph, skeleton, retarget_rig


def image_mask(layer,shape):
    if 'mask_png' not in layer:return np.full(shape,255,np.uint8)
    with Image.open(io.BytesIO(base64.b64decode(layer['mask_png']))) as im:
        if im.size!=shape[::-1] or im.mode!='L':raise ValueError('Layer mask resolution differs from the template')
        return np.array(im)


def store_image_mask(layer,mask):
    buf=io.BytesIO();Image.fromarray(mask).save(buf,'PNG');layer['mask_png']=base64.b64encode(buf.getvalue()).decode()


def transfer(project):
    base=project.base; target=project.target
    h,w=base.color.shape[:2]
    tex=np.c_[base.uv*[w,h]-.5,np.zeros(len(base.p))]
    face,bary,_=raster(tex,base.tri,w,h); valid=face>=0
    if target.color is None:
        return base.color.copy(),np.zeros((h,w),F32),face,bary
    fi,ba=face[valid],bary[valid]
    xyz=interp(project.fit,base.tri,fi,ba)
    n=unit(interp(project.fit_n,base.tri,fi,ba))
    donor=project.apply_final_xform(psr_inverse(project.donor,project.cfg['source_psr'])).astype(F32)
    bounds=(np.minimum(base.p.min(0),project.fit.min(0)),np.maximum(base.p.max(0),project.fit.max(0))); size=896
    total=np.zeros((len(fi),3),F32);weight=np.zeros(len(fi),F32)
    coverage=np.zeros(len(fi),F32)
    for angles in [(0,0),(45,0),(-45,0),(90,0),(-90,0),(150,0),(-150,0),(0,55),(0,-45)]:
        dp,_=camera(donor,size,size,angles,bounds=bounds); df,db,depth=raster(dp,target.tri,size,size,cull=1)
        bp,rot=camera(project.fit,size,size,angles,bounds=bounds); _,_,own=raster(bp,base.tri,size,size)
        q,_=camera(xyz,size,size,angles,bounds=bounds);x,y=np.rint(q[:,:2]).astype(int).T
        fr= (x>=0)&(y>=0)&(x<size)&(y<size);x=x.clip(0,size-1);y=y.clip(0,size-1)
        dot=n@rot[2]
        diff=abs(q[:,2]-depth[y,x])
        take=fr & (dot>.12)&(df[y,x]>=0)&(diff<.014)&(q[:,2]>=own[y,x]-.0025)
        ix=np.flatnonzero(take)
        if not len(ix): continue
        xx,yy=x[ix],y[ix]
        uv=interp(target.uv,target.tri,df[yy,xx],db[yy,xx])
        confidence=(1-ramp(diff[ix],.005,.014))*ramp(dot[ix],.12,.6)
        ww=dot[ix]**4*confidence
        total[ix]+=sample(target.color,uv)*ww[:,None];weight[ix]+=ww
        coverage[ix]=np.maximum(coverage[ix],confidence)
    rgb=base.color.copy();rgb[valid]=np.uint8((total/np.maximum(weight[:,None],1.e-8)).clip(0,255))
    # The donor's open eyes are painted into its bust. Keep iris colour off Jason's lids.
    orig=interp(base.p,base.tri,fi,ba)
    anchor={a['name']:np.array(a['source']) for a in project.cfg['landmarks']}
    for side in ['L','R']:
        keys=[f'{side} inner eye',f'{side} outer eye']
        if all(k in anchor for k in keys):
            a,b=[anchor[k] for k in keys]; mid=(a+b)/2
            r=((orig[:,0]-mid[0])/(.55*abs(a[0]-b[0])+1e-7))**2+((orig[:,1]-mid[1])/.0038)**2
            coverage*=np.where(abs(orig[:,2]-mid[2])<.014,ramp(r,.55,1.35),1.)
    alpha=np.zeros((h,w),F32)
    alpha[valid]=coverage*interp(project.protect[:,None],base.tri,fi,ba)[:,0]
    return rgb,alpha,face,bary


_DILATE_CACHE={}


def _dilation_map(face, good):
    key=(id(face),good.shape)
    cached=_DILATE_CACHE.get(key)
    if cached is not None:
        return cached
    dist,idx=distance_transform_edt(~good,return_indices=True)
    pad=(dist>0)&(dist<=4)
    res=(pad,idx[0,pad],idx[1,pad])
    if len(_DILATE_CACHE)>8:_DILATE_CACHE.clear()
    _DILATE_CACHE[key]=res
    return res


def load_eye_rgba(glb):
    m=glb.doc['materials'][glb.prim['material']]
    tex_idx=m['pbrMetallicRoughness']['baseColorTexture']['index']
    img_idx=glb.doc['textures'][tex_idx]['source']
    im_spec=glb.doc['images'][img_idx]
    if 'bufferView' in im_spec:
        raw=bytes(glb.view(im_spec['bufferView']))
        with Image.open(io.BytesIO(raw)) as img:
            arr=np.asarray(img.convert('RGBA'),np.uint8)
    else:
        with Image.open(glb.path.parent/im_spec['uri']) as img:
            arr=np.asarray(img.convert('RGBA'),np.uint8)
    return img_idx,arr


def recolor_eye_texture(base_rgba, spec, character="jason"):
    if character=="lucia":
        from lucia_eyes import preview
        return preview(base_rgba,spec)
    if not spec or not spec.get('enabled',False):
        return base_rgba
    out=base_rgba.copy()
    rgb=base_rgba[:,:,:3].astype(F32)/255.0
    a=base_rgba[:,:,3].astype(F32)/255.0
    # Exact ped_standard_eye iris blend mask from alpha channel
    iris_w=np.clip(a*2.0,0.0,1.0)
    lum=0.299*rgb[:,:,0]+0.587*rgb[:,:,1]+0.114*rgb[:,:,2]
    # Keep pitch-black pupil untouched while smoothly coloring the iris fibers
    pupil_keep=ramp(lum,0.07,0.20)
    m=(iris_w*pupil_keep)[:,:,None]

    target=np.asarray(spec.get('iris_rgb',[70,130,180]),F32)/255.0
    sat=float(np.clip(spec.get('saturation',1.0),0.0,2.5))
    bright=float(np.clip(spec.get('brightness',1.0),0.3,2.2))
    t_lum=float(0.299*target[0]+0.587*target[1]+0.114*target[2])
    # Adjust target saturation around its luminance while preserving target brightness
    t_adj=np.clip(t_lum+(target-t_lum)*sat,0.0,1.0)
    iris_core=(iris_w>0.5)&(lum>0.12)
    ref_lum=float(lum[iris_core].mean()) if iris_core.any() else 0.35
    ref_lum=max(ref_lum,0.20)
    # Modulate chosen target color by normalized original iris fiber detail
    fiber=np.clip(lum/ref_lum,0.0,2.2)
    colored=np.clip(fiber[:,:,None]*t_adj[None,None,:]*bright,0.0,1.0)
    blended=rgb*(1.0-m)+colored*m
    out[:,:,:3]=np.uint8(np.clip(blended*255.0,0,255))
    return out


# These are provisional display-space calibration anchors, not the shader equation.
# The warm anchor is based on the reported successful dark-brown test.
_MELANIN_RGB = np.array([145.0, 89.0, 51.0])
_STROMA_RGB = np.array([95.0, 170.0, 255.0])
_EYE_LUMA = np.array([0.299, 0.587, 0.114])


def _iris_pigment_mix(target_rgb255):
    """Approximate a target with two nonnegative pigments; exact RGB is not guaranteed."""
    from scipy.optimize import nnls
    t = np.clip(np.asarray(target_rgb255, np.float64), 0, 255)
    basis = np.stack([_MELANIN_RGB, _STROMA_RGB], axis=1)
    # Warm brown/amber targets use only warm pigment. Do not classify green
    # merely by comparing blue and red, and do not add cool pigment to brown.
    if t[0] > 0 and t[1] <= .74*t[0] and t[2] <= t[1]:
        coeff = np.array([1., 0.])
    elif t[2] >= t[1] >= t[0] and t[2] > 1.20*t[0]:
        coeff = np.array([0., 1.])
    else:
        coeff, _ = nnls(basis, t)
    # Match luminance as far as the two-channel gamut permits; scale together
    # rather than clipping each coefficient independently and changing hue.
    lum = float(_EYE_LUMA @ (basis @ coeff))
    if lum <= 1e-8:
        return 0., 0.
    coeff *= float(_EYE_LUMA @ t) / lum
    return tuple(float(v) for v in coeff)


def recolor_eye_iris_mask(stock_rgba, spec):
    """Experimental packed iris recolor; preserve native mip alpha and pupil.

    R/G/B channel roles are inferred from prior in-game experiments, not a
    complete shader reverse engineering. Never treat alpha as transparency.
    """
    if not spec or not spec.get('enabled', False):
        return stock_rgba.copy()
    stock = np.asarray(stock_rgba, dtype=np.uint8)
    R, G, B, A = stock.astype(F32).transpose(2, 0, 1)
    h, w = R.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - (w-1)*.5, yy - (h-1)*.5)
    pupil = (dist < w * 15.0/256.0) & (R < 5) & (G < 5) & (B < 5)
    iris = (A > 0) & ~pupil
    target = np.asarray(spec.get('iris_rgb', [70,130,180]), F32)/255.
    sat = float(np.clip(spec.get('saturation',1.),0.,2.5))
    bright = float(np.clip(spec.get('brightness',1.),.3,2.2))
    lum = float(_EYE_LUMA @ target)
    t_adj = np.clip(lum + (target-lum)*sat, 0., 1.)
    m, c = _iris_pigment_mix(t_adj*255.)
    # Brightness changes pigment strength without changing their ratio.
    m, c = m*bright, c*bright
    scale = max(1.,m,c); m,c=m/scale,c/scale

    # Optional controlled experiments, deliberately not normal UI settings.
    import os
    probe = os.environ.get('JASONIFIER_EYE_PROBE', '').lower()
    if probe == 'brown': m,c=109./255.,0.
    elif probe == 'red': m,c=1.,0.
    elif probe in ('green','cool'): m,c=0.,1.
    elif probe == 'stock': return stock.copy()
    elif probe not in ('','trace'):
        raise ValueError('Unknown JASONIFIER_EYE_PROBE: '+probe)

    def fibers(src):
        v=src[iris]
        mean=float(v.mean()) if v.size else 1.
        return np.clip(v/max(mean,1.),.15,2.6)

    out=stock.copy()
    # Clear all cool data for warm eyes, including RGB stored outside alpha.
    # At cool settings retain scaled stock border values instead of stock tint.
    out[:,:,0]=np.rint(R*m).clip(0,255).astype(np.uint8)
    out[:,:,1]=np.rint(G*c).clip(0,255).astype(np.uint8)
    out[:,:,2]=np.rint(B*min(c*.55,.7)).clip(0,255).astype(np.uint8)
    if iris.any():
        out[iris,0]=np.rint(m*255.*fibers(G*1.65+R*.50)).clip(0,255).astype(np.uint8)
        out[iris,1]=np.rint(c*255.*fibers(G)).clip(0,255).astype(np.uint8)
    out[pupil,:3]=stock[pupil,:3]
    if c == 0:
        out[:,:,1:3]=0
    return out


def compose(project,bake,live_layer_mask=None):
    donor,confidence,face,bary=bake; good=face>=0
    base=project.base; color=base.color.copy()
    normal=base.normal_map.copy() if base.normal_map is not None else np.full_like(color,[128,128,255])
    live_idx,live_arr=live_layer_mask if live_layer_mask is not None else (None,None)
    for l_idx,layer in enumerate(project.cfg['layers']):
        if not layer.get('enabled',True): continue
        kind=layer['kind']; mask=layer.get('opacity',1.)
        if 'mask_png' in layer:mask=mask*image_mask(layer,face.shape).astype(F32)/255
        vm=live_arr if (live_idx is not None and l_idx==live_idx and live_arr is not None) else project.get_layer_mask(layer)
        if vm is not None and (vm<0.9999).any():
            lpaint=np.zeros(face.shape,F32)
            lpaint[good]=interp(vm[:,None],base.tri,face[good],bary[good])[:,0]
            mask=mask*lpaint
        if kind=='transfer': im=donor;mask=confidence*mask
        elif kind=='hsl':
            if layer.get('hue',0)==0 and layer.get('saturation',1)==1 and layer.get('lightness',0)==0:continue
            x=color.astype(F32)/255;hi=x.max(2);lo=x.min(2);l=(hi+lo)/2;ch=hi-lo
            sat=ch/np.maximum(1-abs(2*l-1),1e-8)
            ph=np.asarray(Image.fromarray(color).convert('HSV'))[:,:,0].astype(F32)/255
            ph=(ph+layer.get('hue',0)/360)%1
            sat=np.clip(sat*layer.get('saturation',1),0,1);l=np.clip(l+layer.get('lightness',0),0,1)
            k=(ph[:,:,None]*12+np.array([0,8,4]))%12
            im=(l[:,:,None]-sat[:,:,None]*np.minimum(l,1-l)[:,:,None]*np.clip(np.minimum(k-3,9-k),-1,1))*255
        elif kind in ('base image','normal image'):
            p=(project.path.parent/layer['file']).resolve()
            dest=normal if kind=='normal image' else color
            with Image.open(p) as img: im=np.asarray(img.convert('RGB').resize((dest.shape[1],dest.shape[0]),Image.Resampling.LANCZOS))
            if kind=='normal image':
                a=normal.astype(F32)/127.5-1;b=im.astype(F32)/127.5-1
                if isinstance(mask,np.ndarray):
                    if mask.shape[:2]!=(dest.shape[0],dest.shape[1]):
                        mask=np.asarray(Image.fromarray(mask).resize((dest.shape[1],dest.shape[0])))
                    mask=mask[:,:,None]
                normal=np.uint8(np.clip((unit(a*(1-mask)+b*mask)+1)*127.5,0,255))
                continue
        elif kind=='levels':
            black,white=layer.get('black',0),layer.get('white',255)
            im=255*np.clip((color.astype(F32)-black)/max(1,white-black),0,1)**(1/max(.01,layer.get('gamma',1)))
        elif kind=='curves':
            points=np.asarray(layer['points'])
            im=np.interp(color,points[:,0],points[:,1])
        else: raise ValueError(f'Unknown layer type {kind}')
        if isinstance(mask,np.ndarray): mask=mask[:,:,None]
        color=np.uint8(np.clip(color*(1-mask)+im*mask,0,255))
    # Dilate four texels across UV island edges to support bilinear sampling (cached per UV layout).
    pad,p0,p1=_dilation_map(face,good)
    color[pad]=color[p0,p1]
    return color,normal


def embed_images(g,replacements=None):
    replacements=replacements or {}
    g.data=bytearray(g.data)
    # Drop external references, leaving the original image slots intact.
    for i,im in enumerate(g.doc.get('images',[])):
        if i in replacements:
            stream=io.BytesIO();Image.fromarray(replacements[i]).save(stream,format='PNG');data=stream.getvalue()
        elif 'uri' in im:
            data=(g.path.parent/im['uri']).read_bytes()
        else:continue
        start=len(g.data);g.data.extend(data);g.data.extend(b'\0'*(-len(g.data)%4))
        bv=len(g.doc['bufferViews']);g.doc['bufferViews'].append(dict(buffer=0,byteOffset=start,byteLength=len(data)))
        im.pop('uri',None);im.update(bufferView=bv,mimeType='image/png')
    g.doc['buffers'][0]['byteLength']=len(g.data)


def assemble(head,eyes,path):
    h,e=head.doc,eyes.doc
    has_skins=bool(h.get('skins') and e.get('skins'))
    if has_skins:
        names=lambda d:[d['nodes'][i]['name'] for i in d['skins'][0]['joints']]
        hn=names(h)
        if hn!=names(e)[:len(hn)]:raise ValueError('Incompatible head and eye joint palettes')
    start=len(eyes.data);eyes.data.extend(head.data)
    vo=len(e['bufferViews']); ao=len(e['accessors']);ioff=len(e['images'])
    so=len(e['samplers']);to=len(e['textures']);mo=len(e['materials'])
    for v in h['bufferViews']:
        e['bufferViews'].append(dict(v,byteOffset=start+v.get('byteOffset',0)))
    for entry in h['accessors']:
        a=copy.deepcopy(entry)
        if 'bufferView' in a:a['bufferView']+=vo
        if 'sparse' in a:
            for k in ('indices','values'):a['sparse'][k]['bufferView']+=vo
        e['accessors'].append(a)
    e['images'].extend(dict(im,bufferView=im['bufferView']+vo) for im in h['images'])
    e['samplers'].extend(h['samplers'])
    e['textures'].extend(dict(t,source=t['source']+ioff,sampler=t['sampler']+so) for t in h['textures'])
    def slots(obj):
        for k,v in obj.items():
            if k=='extras' or not isinstance(v,dict):continue
            if 'index' in v and 'texture' in k.lower():v['index']+=to
            else:slots(v)
    for m in copy.deepcopy(h['materials']):
        slots(m);e['materials'].append(m)
    mesh=copy.deepcopy(h['meshes'][0])
    for pr in mesh['primitives']:
        pr['indices']+=ao;pr['material']+=mo
        for attr in [pr['attributes']]+pr.get('targets',[]):
            for k in attr:attr[k]+=ao
    node=dict(name=mesh['name'],mesh=len(e['meshes']))
    if has_skins:node['skin']=0
    e['scenes'][0]['nodes'].append(len(e['nodes']));e['nodes'].append(node);e['meshes'].append(mesh)
    if 'extras' in e['scenes'][0] and 'extras' in h['scenes'][0] and 'parts' in e['scenes'][0]['extras'] and 'parts' in h['scenes'][0]['extras']:
        e['scenes'][0]['extras']['parts']+=h['scenes'][0]['extras']['parts']
    exts=sorted(set(e.get('extensionsUsed',[]))|set(h.get('extensionsUsed',[])))
    if exts:e['extensionsUsed']=exts
    e['buffers'][0]['byteLength']=len(eyes.data);eyes.save(path)


def write_assets(project,folder,color,normal):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    g=GLB(project.resolve('base'));eg=GLB(project.resolve('eyes'))
    world,_=skeleton(eg)
    centers={side:next(world[i][:3,3] for i,n in enumerate(eg.doc['nodes']) if n.get('name')==f'FB_{side}_Eyeball_Roll') for side in ['L','R']}
    shift=retarget_rig(eg,project,centers);retarget_rig(g,project,centers)
    ep=eg.attr('POSITION').copy()
    eye_shifts_pre,_,eye_scales=project.compute_eye_transform(centers)
    ep,_=project.transform_eye_points(ep,centers,eye_shifts_pre,eye_scales)
    eg.write_array(eg.prim['attributes']['POSITION'],ep)
    g.write_array(g.prim['attributes']['POSITION'],project.fit)
    g.write_array(g.prim['attributes']['NORMAL'],project.fit_n)
    for t in g.prim.get('targets',[]):
        idx,d=morph(g,t['POSITION']);d[:]=np.einsum('nij,nj->ni',project.jac[idx],d)
        a=g.doc['accessors'][t['POSITION']]
        if 'sparse' in a:
            a['min']=np.minimum(d.min(0),0).tolist();a['max']=np.maximum(d.max(0),0).tolist()
        else: a['min']=d.min(0).tolist();a['max']=d.max(0).tolist()
    m=g.doc['materials'][g.prim['material']];images=g.doc['textures']
    slots={images[m['pbrMetallicRoughness']['baseColorTexture']['index']]['source']:color,
           images[m['normalTexture']['index']]['source']:normal}
    eye_slots={}
    eye_col_spec=project.cfg.get('eye_color')
    if eye_col_spec and eye_col_spec.get('enabled',False):
        img_idx,orig_rgba=load_eye_rgba(eg)
        eye_slots[img_idx]=recolor_eye_texture(orig_rgba,eye_col_spec,project.character)
    embed_images(g,slots);embed_images(eg,eye_slots)
    stem=project.path.stem
    g.save(folder/f'{stem}_Head.glb');eg.save(folder/f'{stem}_Eyes.glb')
    assemble(g,eg,folder/f'{stem}.glb')
    Image.fromarray(color).save(folder/f'{stem}_BaseColor.png')
    Image.fromarray(normal).save(folder/f'{stem}_Normal.png')
    return {k:(v*1000).round(3).tolist() for k,v in shift.items()}
