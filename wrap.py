import base64
import json
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix, diags, eye as sp_eye
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve

from mesh import GLB, Surface, load_surface, F32, unit, raster, camera, interp, sample, ROOT

# Canonical Sims-style anatomical facial control nodes (exact UV-anchored for BOTH Jason mr1 and Lucia fr1)
# Format: (name, group, (u, v), default_radius_m, mirror_name_or_None)
FACE_NODE_SPECS = [
    ('Crown',          'skull', (0.278687, 0.006714), 0.075, None),
    ('Forehead',       'brow',  (0.500000, 0.210815), 0.052, None),
    ('Glabella',       'brow',  (0.500000, 0.286011), 0.026, None),
    ('L Brow Arch',    'brow',  (0.577026, 0.270752), 0.028, 'R Brow Arch'),
    ('R Brow Arch',    'brow',  (0.422974, 0.270752), 0.028, 'L Brow Arch'),
    ('L Temple',       'brow',  (0.692383, 0.290039), 0.042, 'R Temple'),
    ('R Temple',       'brow',  (0.307617, 0.290039), 0.042, 'L Temple'),
    ('L Eye',          'eye',   (0.584351, 0.322754), 0.025, 'R Eye'),
    ('R Eye',          'eye',   (0.423218, 0.320923), 0.025, 'L Eye'),
    ('L Upper Lid',    'eye',   (0.584351, 0.322754), 0.015, 'R Upper Lid'),
    ('R Upper Lid',    'eye',   (0.423218, 0.320923), 0.015, 'L Upper Lid'),
    ('L Lower Lid',    'eye',   (0.576538, 0.342163), 0.015, 'R Lower Lid'),
    ('R Lower Lid',    'eye',   (0.418335, 0.342529), 0.015, 'L Lower Lid'),
    ('L Eye Inner',    'eye',   (0.551270, 0.324097), 0.015, 'R Eye Inner'),
    ('R Eye Inner',    'eye',   (0.448730, 0.322021), 0.015, 'L Eye Inner'),
    ('L Eye Outer',    'eye',   (0.603027, 0.326660), 0.018, 'R Eye Outer'),
    ('R Eye Outer',    'eye',   (0.393433, 0.325073), 0.018, 'L Eye Outer'),
    ('Nose Bridge',    'nose',  (0.495850, 0.345337), 0.025, None),
    ('Nose Tip',       'nose',  (0.497192, 0.404907), 0.022, None),
    ('L Nostril',      'nose',  (0.530762, 0.412109), 0.018, 'R Nostril'),
    ('R Nostril',      'nose',  (0.464600, 0.410645), 0.018, 'L Nostril'),
    ('Upper Lip',      'mouth', (0.495239, 0.476562), 0.019, None),
    ('Lower Lip',      'mouth', (0.493896, 0.519775), 0.019, None),
    ('L Mouth Corner', 'mouth', (0.544800, 0.489990), 0.019, 'R Mouth Corner'),
    ('R Mouth Corner', 'mouth', (0.446655, 0.487305), 0.019, 'L Mouth Corner'),
    ('L Cheekbone',    'cheek', (0.600464, 0.399048), 0.038, 'R Cheekbone'),
    ('R Cheekbone',    'cheek', (0.389282, 0.398071), 0.038, 'L Cheekbone'),
    ('L Cheek',        'cheek', (0.638550, 0.467529), 0.034, 'R Cheek'),
    ('R Cheek',        'cheek', (0.361450, 0.467529), 0.034, 'L Cheek'),
    ('L Jaw Angle',    'jaw',   (0.642578, 0.562134), 0.044, 'R Jaw Angle'),
    ('R Jaw Angle',    'jaw',   (0.343262, 0.541260), 0.044, 'L Jaw Angle'),
    ('Chin',           'jaw',   (0.490234, 0.567017), 0.034, None),
    ('L Ear',          'ear',   (0.823364, 0.374390), 0.038, 'R Ear'),
    ('R Ear',          'ear',   (0.173340, 0.364380), 0.038, 'L Ear'),
]
FACE_NODE_BY_NAME = {s[0]: s for s in FACE_NODE_SPECS}


def encode(values):
    return base64.b64encode(zlib.compress(np.asarray(values,dtype='<f4').tobytes())).decode('ascii')


def decode(text, count):
    a=np.frombuffer(zlib.decompress(base64.b64decode(text)),dtype='<f4')
    if len(a)!=count or not np.isfinite(a).all(): raise ValueError('Invalid paint mask')
    return a.copy().clip(0,1)


def ramp(x, a, b):
    u=np.clip((x-a)/(b-a),0,1)
    return u*u*(3-2*u)


def relative(path,folder):
    try:return os.path.relpath(path,folder)
    except ValueError:return str(Path(path).resolve())


def psr(p, spec):
    return (p*np.asarray(spec['scale'])) @ Rotation.from_euler('xyz',spec['rotation'],degrees=True).as_matrix().T + spec['position']


def psr_inverse(p,spec):
    return ((p-spec['position']) @ Rotation.from_euler('xyz',spec['rotation'],degrees=True).as_matrix())/spec['scale']


def place(p,spec):
    return np.asarray(psr(p,spec),dtype=F32)


def _prepare_grad_cache(base, tri):
    n=len(base); left=np.zeros((n,3,3),np.float64)
    edges=np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]))
    edges=np.vstack((edges,edges[:,::-1])); a,b=edges.T
    p=base[b].astype(np.float64)-base[a].astype(np.float64)
    scale=np.maximum(np.linalg.norm(p,axis=1),1e-7)[:,None]
    p=p/scale
    np.add.at(left,a,p[:,:,None]*p[:,None,:])
    bn=np.cross(base[tri[:,1]]-base[tri[:,0]],base[tri[:,2]]-base[tri[:,0]])
    nb=np.zeros((n,3),np.float64)
    for col in tri.T:
        np.add.at(nb,col,bn)
    n0=unit(nb)
    left+=n0[:,:,None]*n0[:,None,:]
    inv_left=np.linalg.inv(left+.05*np.eye(3))
    return dict(n=n,a=a,b=b,p=p,scale=scale,n0=n0,inv_left=inv_left)


def normals(points,tri,original,base,cache=None):
    # Keep the authored split normals, transported by the local deformation gradient.
    jac=gradients(base,points,tri,original,cache=cache)
    return unit(np.linalg.solve(jac.transpose(0,2,1),original[:,:,None])[:,:,0]).astype(F32),jac


def gradients(base,fit,tri,original,cache=None):
    # Least-squares local tangent map, with a normal constraint to preserve thickness.
    if cache is None:
        cache=_prepare_grad_cache(base,tri)
    n=cache['n']; a=cache['a']; b=cache['b']; p=cache['p']; scale=cache['scale']
    n0=cache['n0']; inv_left=cache['inv_left']
    right=np.zeros((n,3,3),np.float64)
    q=(fit[b].astype(np.float64)-fit[a].astype(np.float64))/scale
    np.add.at(right,a,q[:,:,None]*p[:,None,:])
    fn=np.cross(fit[tri[:,1]]-fit[tri[:,0]],fit[tri[:,2]]-fit[tri[:,0]])
    na=np.zeros((n,3),np.float64)
    for col in tri.T:
        np.add.at(na,col,fn)
    n1=unit(na)
    right+=n1[:,:,None]*n0[:,None,:]
    jac=(right+.05*np.eye(3)) @ inv_left
    u,s,v=np.linalg.svd(jac)
    return (u*np.clip(s,.55,1.85)[:,None,:]) @ v


class Project:
    def __init__(self,path):
        self.path=Path(path).resolve()
        self.cfg=json.loads(self.path.read_text('utf-8'))
        fmt,ver=self.cfg.get('format'),self.cfg.get('version')
        if (fmt,ver) not in (('Jasonifier',1),('Luciafier',1)):
            raise ValueError('Unsupported Jasonifier / Luciafier project version')
        char=str(self.cfg.get('character') or '').lower()
        if not char:
            char='lucia' if (fmt=='Luciafier' or self.path.suffix.lower()=='.lsnf') else 'jason'
        self.character='lucia' if char=='lucia' else 'jason'
        self.character_label='Lucia' if self.character=='lucia' else 'Jason'
        self.project_ext='.lsnf' if self.character=='lucia' else '.jsnf'
        self.base_glb=GLB(self.resolve('base')); self.base=Surface(self.base_glb)
        self.target=load_surface(self.resolve('target'))
        n=len(self.base.p)
        self.mask=decode(self.cfg['geometry_mask'],n) if self.cfg.get('geometry_mask') else np.ones(n,F32)
        self.paint=decode(self.cfg['texture_mask'],n) if self.cfg.get('texture_mask') else np.ones(n,F32)
        self.sculpt=np.zeros((n,3),F32)
        if self.cfg.get('sculpt_offsets'):
            data=np.frombuffer(zlib.decompress(base64.b64decode(self.cfg['sculpt_offsets'])),'<f4')
            if data.size!=3*n or not np.isfinite(data).all():raise ValueError('Invalid sculpt offsets')
            self.sculpt[:]=data.reshape(n,3)
        # Build the smoothing stencil on welded geometry, so adjacent UV islands move together.
        welded,self.weld=np.unique(self.base.p.round(6),axis=0,return_inverse=True)
        _,self.representative=np.unique(self.weld,return_index=True)
        t=self.weld[self.base.tri];edges=np.vstack((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]))
        edges,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
        self.wire_edges=np.ascontiguousarray(self.representative[edges],dtype=np.int32)
        edges_both=np.vstack((edges,edges[:,::-1]));i,j=edges_both.T
        weights=1/np.maximum(np.linalg.norm(welded[i]-welded[j],axis=1),1.e-5)
        graph=csr_matrix((weights,(i,j)),shape=(len(welded),len(welded)))
        self.neighbors=diags(1/np.maximum(np.asarray(graph.sum(1)).ravel(),1.e-6))@graph
        L=(sp_eye(len(welded),format='csr')-self.neighbors).tocsr()
        self._lap_ltl=(L.T@L).tocsr()
        self._rep_tree=cKDTree(self.base.p[self.representative])
        # Lock the game's open collar boundary (front, sides & back) so warp, sculpt, and
        # final_head_xform can NEVER tear the neck seam on either Jason or Lucia.
        lower=edges[(counts==1)&(welded[edges,1].max(1)<welded[:,1].min()+.075)]
        if len(lower):
            collar_dist=cKDTree(welded[np.unique(lower)]).query(self.base.p)[0]
            self.collar_guard=ramp(collar_dist,.0015,.042).astype(F32)
            self.sculpt_guard=ramp(collar_dist,.0005,.022).astype(F32)
        else:
            self.collar_guard=np.ones(n,F32)
            self.sculpt_guard=np.ones(n,F32)
        self._layer_mask_cache={}
        self._geom_ver=0
        self._grad_cache=_prepare_grad_cache(self.base.p,self.base.tri)
        self.eye_sockets=self._detect_eye_sockets(t)
        self._init_face_nodes(welded,edges)
        self.rebuild()

    def _init_face_nodes(self, welded, edges):
        """Build geodesic distance fields + ear-rig bone masks for Sims-style interactive facial nodes."""
        n_w=len(welded)
        uv_tree=cKDTree(self.base.uv)
        edge_len=np.linalg.norm(welded[edges[:,0]]-welded[edges[:,1]],axis=1)
        G=csr_matrix(
            (np.r_[edge_len,edge_len],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),
            shape=(n_w,n_w)
        )
        # Extract real GTA VI EarRig_L_* / EarRig_R_* bone weights so Ear nodes never pull the skull
        ear_masks={'L':np.ones(n_w,F32),'R':np.ones(n_w,F32)}
        try:
            g=self.base_glb
            sk=g.doc['skins'][0]['joints']
            jnames=[g.doc['nodes'][j].get('name','') for j in sk]
            w_ear={'L':np.zeros(len(self.base.p),np.float64),'R':np.zeros(len(self.base.p),np.float64)}
            for k in ('0','1'):
                if 'JOINTS_'+k not in g.prim['attributes']: continue
                ji=g.attr('JOINTS_'+k); wi=g.attr('WEIGHTS_'+k).astype(np.float64)
                if np.issubdtype(g.attr('WEIGHTS_'+k).dtype,np.integer):
                    wi/=np.iinfo(g.attr('WEIGHTS_'+k).dtype).max
                for side in ('L','R'):
                    b_ids=[bi for bi,nm in enumerate(jnames) if nm.startswith(f'EarRig_{side}_')]
                    if b_ids:
                        m=np.isin(ji,b_ids)
                        w_ear[side]+=(wi*m).sum(axis=1)
            for side in ('L','R'):
                wr=np.zeros(n_w,np.float64)
                np.maximum.at(wr,self.weld,w_ear[side])
                if wr.max()>0.3:
                    ear_masks[side]=np.clip(wr*1.6,0.0,1.0).astype(F32)
        except Exception:
            pass

        node_w_ids=[]
        node_v_ids=[]
        for name,grp,uv_pt,rad,mir in FACE_NODE_SPECS:
            _,vi=uv_tree.query(uv_pt)
            node_v_ids.append(int(vi))
            node_w_ids.append(int(self.weld[vi]))
        # Single fast multi-source Dijkstra across all 32 anatomical nodes (~5 ms total!)
        max_lim=max(s[3] for s in FACE_NODE_SPECS)*1.85
        dmat=dijkstra(G,directed=False,indices=node_w_ids,limit=max_lim)
        self.face_nodes_meta=[]
        for idx,(name,grp,uv_pt,rad,mir) in enumerate(FACE_NODE_SPECS):
            side='L' if name.startswith('L ') else ('R' if name.startswith('R ') else None)
            ear_m=ear_masks[side] if (grp=='ear' and side in ear_masks) else None
            is_whole_eye=(name in ('L Eye','R Eye'))
            gd=dmat[idx].astype(F32)
            bpos=welded[node_w_ids[idx]].astype(np.float64)
            if is_whole_eye and side in getattr(self,'eye_sockets',{}):
                sock=self.eye_sockets[side]
                # Whole-eye node: geodesic distance from the ENTIRE inner eyelid rim (ring[1]),
                # with rings[0..1] locked at 0.0 so socket cup + lids + eyeball move 100% together!
                rim1=sock['rings'][1] if len(sock['rings'])>1 else sock['rings'][0]
                gd=dijkstra(G,directed=False,indices=rim1,min_only=True,limit=max_lim).astype(F32)
                for r_lock in sock['rings'][:2]:
                    gd[r_lock]=0.0
                bpos=sock['center'].astype(np.float64)
            self.face_nodes_meta.append(dict(
                name=name,group=grp,mirror=mir,side=side,whole_eye=is_whole_eye,
                v_idx=node_v_ids[idx],w_idx=node_w_ids[idx],
                base_pos=bpos,
                default_radius=float(rad),
                geo_dist=gd,
                ear_mask=ear_m,
            ))
        self._face_nodes_meta_map={m['name']:m for m in self.face_nodes_meta}
        self._node_delta_cache=None

    def get_face_node(self, name):
        fn=self.cfg.get('face_nodes') or {}
        d=fn.get(name) or {}
        mv=d.get('move',[0.0,0.0,0.0])
        return dict(
            move=[float(mv[0]),float(mv[1]),float(mv[2])],
            scale=float(d.get('scale',0.0)),
            tilt=float(d.get('tilt',0.0)),
            radius=float(d.get('radius',1.0)),
        )

    def set_face_node(self, name, move=None, scale=None, tilt=None, radius=None, mirror=False):
        if name not in self._face_nodes_meta_map: return
        cur=self.get_face_node(name)
        if move is not None: cur['move']=[float(move[0]),float(move[1]),float(move[2])]
        if scale is not None: cur['scale']=float(np.clip(scale,-0.6,0.9))
        if tilt is not None: cur['tilt']=float(np.clip(tilt,-25.0,25.0))
        if radius is not None: cur['radius']=float(np.clip(radius,0.45,1.85))
        fn=self.cfg.setdefault('face_nodes',{})
        def _store(k, val):
            is_zero=(abs(val['move'][0])<1e-7 and abs(val['move'][1])<1e-7 and abs(val['move'][2])<1e-7
                     and abs(val['scale'])<1e-5 and abs(val['tilt'])<1e-4 and abs(val['radius']-1.0)<1e-4)
            if is_zero: fn.pop(k,None)
            else: fn[k]=val
        _store(name,cur)
        if mirror:
            mir_name=self._face_nodes_meta_map[name]['mirror']
            if mir_name:
                m_val=dict(
                    move=[-cur['move'][0],cur['move'][1],cur['move'][2]],
                    scale=cur['scale'],
                    tilt=cur['tilt'],
                    radius=cur['radius'],
                )
                _store(mir_name,m_val)
        if not fn: self.cfg.pop('face_nodes',None)
        self._node_delta_cache=None

    def reset_face_node(self, name, mirror=False):
        self.set_face_node(name,move=[0.0,0.0,0.0],scale=0.0,tilt=0.0,radius=1.0,mirror=mirror)

    def reset_all_face_nodes(self):
        self.cfg.pop('face_nodes',None)
        self._node_delta_cache=None

    @staticmethod
    def _tilt_disp(rel, tilt_deg, side, w):
        """Local weighted rotation around node pivot:
        - Paired L/R nodes: Z-axis roll (outer corner UP for +deg -> Canthal Tilt / Brow Slant!)
        - Center nodes: X-axis pitch (+deg tilts front UP -> Nose upturn / Forehead slope!)
        """
        ang=np.radians(tilt_deg)*w
        c=np.cos(ang); s=np.sin(ang)
        out=np.zeros_like(rel)
        if side in ('L','R'):
            if side=='R': s=-s
            out[:,0]=rel[:,0]*(c-1.0)-rel[:,1]*s
            out[:,1]=rel[:,0]*s+rel[:,1]*(c-1.0)
        else:
            out[:,1]=rel[:,1]*(c-1.0)+rel[:,2]*s
            out[:,2]=-rel[:,1]*s+rel[:,2]*(c-1.0)
        return out

    def face_node_delta(self):
        """Return (N, 3) float32 displacement from all active Sims-style facial nodes (cached)."""
        fn=self.cfg.get('face_nodes')
        if not fn:
            return None
        key=tuple((k,tuple(v.get('move',(0,0,0))),float(v.get('scale',0.0)),float(v.get('tilt',0.0)),float(v.get('radius',1.0))) for k,v in sorted(fn.items()))
        if self._node_delta_cache is not None and self._node_delta_cache[0]==key:
            return self._node_delta_cache[1]
        welded=self.base.p[self.representative].astype(np.float64)
        disp_w=np.zeros_like(welded)
        for k,v in fn.items():
            meta=self._face_nodes_meta_map.get(k)
            if meta is None: continue
            mv=np.asarray(v.get('move',[0.0,0.0,0.0]),np.float64)
            sc=float(v.get('scale',0.0))
            tl=float(v.get('tilt',0.0))
            rm=float(np.clip(v.get('radius',1.0),0.45,1.85))
            if np.linalg.norm(mv)<1e-8 and abs(sc)<1e-6 and abs(tl)<1e-4: continue
            rad=meta['default_radius']*rm
            d=meta['geo_dist']
            active=d<rad
            if not active.any(): continue
            u=d[active]/rad
            w=(1.0-u*u)
            w=w*w
            if meta['ear_mask'] is not None:
                w=w*meta['ear_mask'][active]
            w64=w.astype(np.float64)
            if abs(tl)>=1e-4 or abs(sc)>=1e-6:
                rel=welded[active]-meta['base_pos'][None,:]
                if abs(tl)>=1e-4:
                    disp_w[active]+=self._tilt_disp(rel,tl,meta['side'],w64)
                if abs(sc)>=1e-6:
                    sc_eff=(sc*0.55) if meta.get('whole_eye') else sc
                    disp_w[active]+=rel*(sc_eff*w64[:,None])
            if np.linalg.norm(mv)>=1e-8:
                disp_w[active]+=mv[None,:]*w64[:,None]
        out=disp_w[self.weld].astype(F32)
        self._node_delta_cache=(key,out)
        return out

    def face_node_positions(self):
        """Return dict {name: 3D position in current fit space} for all 32 anatomical nodes."""
        return {m['name']:self.fit[m['v_idx']].copy() for m in self.face_nodes_meta}

    def bake_face_nodes_to_sculpt(self):
        nd=self.face_node_delta()
        if nd is None: return False
        self.sculpt[:]+=nd
        self.cfg.pop('face_nodes',None)
        self._node_delta_cache=None
        self.apply_mask()
        return True

    def _detect_eye_sockets(self, t_weld):
        """Detect Jason's exact inner eye-socket topological rings (pole + lid margin + orbital rings)."""
        sockets={}
        if 'eyes' not in self.cfg:
            return sockets
        try:
            eg=GLB(self.resolve('eyes'))
            world,_=skeleton(eg)
            centers={s:next(world[i][:3,3] for i,n in enumerate(eg.doc['nodes']) if n.get('name')==f'FB_{s}_Eyeball_Roll') for s in ['L','R']}
        except Exception:
            return sockets
        base_rep=self.base.p[self.representative].astype(np.float64)
        adj=[set() for _ in range(len(base_rep))]
        for a,b,c in t_weld:
            adj[a].update((b,c));adj[b].update((a,c));adj[c].update((a,b))
        for side,c_eye in centers.items():
            d=np.linalg.norm(base_rep-c_eye,axis=1)
            pole=int(np.argmin(d))
            if d[pole]>0.005:
                continue
            rings=[np.array([pole],dtype=np.int32)]
            visited={pole}
            cur={pole}
            for _ in range(4):
                nxt=set()
                for v in cur:
                    nxt.update(adj[v]-visited)
                visited.update(nxt)
                cur=nxt
                rings.append(np.array(sorted(nxt),dtype=np.int32))
            sockets[side]=dict(center=np.asarray(c_eye,np.float64),rings=rings)
        return sockets

    def _is_primary_transfer(self, layer):
        if layer is None or layer.get('kind')!='transfer':return False
        for l in self.cfg.get('layers',[]):
            if l.get('kind')=='transfer':
                return l is layer
        return False

    def get_layer_mask(self, layer):
        """Return float32 per-vertex mask (length N) for any material layer."""
        n=len(self.base.p)
        if layer is None:
            return self.paint
        if 'vertex_mask' in layer and layer['vertex_mask']:
            raw=layer['vertex_mask']
            cached=self._layer_mask_cache.get(raw)
            if cached is None:
                cached=decode(raw,n)
                if len(self._layer_mask_cache)>32:self._layer_mask_cache.clear()
                self._layer_mask_cache[raw]=cached
            return cached
        if self._is_primary_transfer(layer):
            return self.paint
        return np.ones(n,F32)

    def set_layer_mask(self, layer, arr):
        """Store per-vertex mask on a material layer (synced with project.paint for primary transfer)."""
        arr=np.asarray(arr,F32).clip(0.,1.)
        if layer is None:
            self.paint[:]=arr
            return
        if self._is_primary_transfer(layer):
            self.paint[:]=arr
            layer.pop('vertex_mask',None)
            return
        if (arr<0.9999).any():
            enc=encode(arr)
            layer['vertex_mask']=enc
            self._layer_mask_cache[enc]=arr.copy()
        else:
            layer.pop('vertex_mask',None)

    def has_layer_mask(self, layer):
        if layer is None:return False
        if 'vertex_mask' in layer and layer['vertex_mask']:return True
        if self._is_primary_transfer(layer):return bool((self.paint<0.9999).any())
        return False

    def resolve(self,key):
        raw=self.cfg[key]
        p=(self.path.parent/raw).resolve()
        if p.is_file():
            return p
        # Portable fallback 1: same folder as the project file (e.g. shared .lsnf/.jsnf + .glb)
        by_name=self.path.parent/Path(raw).name
        if by_name.is_file():
            return by_name.resolve()
        # Portable fallback 2: built-in base/eyes assets regardless of where the project folder sits
        if key=='base':
            fb=ROOT/('base/lucia/Lucia_Head_LOD0.glb' if self.character=='lucia' else 'base/Jason_Head_LOD0.glb')
            if fb.is_file():return fb.resolve()
        elif key=='eyes':
            fb=ROOT/('base/lucia/Lucia_Eyes_LOD0.glb' if self.character=='lucia' else 'base/eyes/Jason_Eyes_LOD0.glb')
            if fb.is_file():return fb.resolve()
        return p

    def save(self,path=None):
        dest=Path(path or self.path).resolve()
        c=self.cfg.copy()
        for k in ['base','target','eyes']:
            if k in c: c[k]=relative(self.resolve(k),dest.parent)
        c['layers']=[dict(x) for x in c['layers']]
        for layer in c['layers']:
            if layer.get('file'):
                layer['file']=relative((self.path.parent/layer['file']).resolve(),dest.parent)
        c.update(geometry_mask=encode(self.mask),texture_mask=encode(self.paint))
        if self.sculpt.any():c['sculpt_offsets']=encode(self.sculpt)
        else:c.pop('sculpt_offsets',None)
        with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=dest.parent,delete=False) as f:
            json.dump(c,f,indent=2,allow_nan=False); tmp=Path(f.name)
        tmp.replace(dest);self.path=dest;self.cfg=c

    def rebuild(self):
        self._donor_tree_cache=None
        self.source=place(self.base.p,self.cfg['source_psr'])
        self.donor=place(self.target.p,self.cfg['target_psr'])
        anchors=self.cfg['landmarks']
        if len(anchors)<4: raise ValueError('Use at least four non-coplanar paired landmarks')
        spec=self.cfg['source_psr']
        a=place(np.array([v['source'] for v in anchors]),spec)
        b=place(np.array([v['target'] for v in anchors]),self.cfg['target_psr'])
        # Evaluate in Jason's original coordinate system, so moving both objects together is neutral.
        a=psr_inverse(a,spec); b=psr_inverse(b,spec)
        base=self.base.p
        # Anchor the lower collar and the back of the cranium where there is no facial correspondence.
        # Exclude any lock anchor near a user landmark so user landmarks are never fought by dummy locks.
        end=base.min(0)[1]; top=base.max(0)[1]; height=top-end
        lock=base[(base[:,1]<end+height*.10) | ((base[:,2]<-.065)&(base[:,1]<end+height*.42))]
        if len(lock):
            lock=lock[cKDTree(a).query(lock)[0]>.025]
        ids=np.unique(np.round(lock/.019),axis=0,return_index=True)[1] if len(lock) else np.empty(0,int)
        anchors0=np.vstack((a,lock[ids])) if len(ids) else a
        offsets=np.vstack((b-a,np.zeros((len(ids),3)))) if len(ids) else (b-a)
        self.field=RBFInterpolator(anchors0,offsets,kernel='thin_plate_spline',smoothing=5.e-7)
        self.protect=np.minimum(ramp(base[:,1],end+height*.05,end+height*.20),self.collar_guard).astype(F32)
        self.warp_delta=self.field(base)
        rough=base+self.warp_delta*self.protect[:,None]
        # Refine frontal skin depth only where both models have a visible outer surface.
        donor_local=psr_inverse(self.donor,spec).astype(F32)
        bounds=(base.min(0),base.max(0)); size=640
        cq,_=camera(base,size,size,bounds=bounds)
        rq,_=camera(rough,size,size,bounds=bounds)
        dq,_=camera(donor_local,size,size,bounds=bounds)
        _,_,sd=raster(cq,self.base.tri,size,size);_,_,dd=raster(dq,self.target.tri,size,size)
        ix,iy=np.rint(cq[:,:2]).astype(int).clip(0,size-1).T
        jx,jy=np.rint(rq[:,:2]).astype(int).clip(0,size-1).T
        residual=np.nan_to_num(dd[jy,jx]-rq[:,2],neginf=0,posinf=0).clip(-.006,.006)
        front=(np.isfinite(sd[iy,ix]) & (abs(sd[iy,ix]-cq[:,2])<.0015) & np.isfinite(dd[jy,jx]))
        # Avoid projecting eyeballs onto lids, collapsing the inner eye-socket gap, or closing inner lips.
        guarded=[p for p,l in zip(a,anchors) if any(s in l['name'].lower() for s in ('eye','lip','mouth'))]
        safe=ramp(cKDTree(guarded).query(base)[0],.005,.015) if guarded else np.ones(len(base),F32)
        if getattr(self,'eye_sockets',None):
            sock_rep=np.ones(len(self.representative),F32)
            for sock in self.eye_sockets.values():
                for r_idx,w_val in [(0,0.0),(1,0.0),(2,0.15),(3,0.65)]:
                    if r_idx<len(sock['rings']):
                        sock_rep[sock['rings'][r_idx]]=np.minimum(sock_rep[sock['rings'][r_idx]],w_val)
            safe=safe*sock_rep[self.weld]
        self.warp_delta[:,2]+=residual*front*ramp(self.base.n[:,2],.25,.75)*safe*.55
        # Preserve Jason's original inner eye-socket gap (Rings 0-2) around each eye's interpolated orbital center.
        if getattr(self,'eye_sockets',None):
            base_rep=self.base.p[self.representative]
            wd_rep=self.warp_delta[self.representative].copy()
            for sock in self.eye_sockets.values():
                rings=sock['rings']
                orbit=np.concatenate([rings[3],rings[4]]) if len(rings)>4 else rings[-1]
                # Interpolated eye center shift from the warped outer orbital rings
                c_shift=np.mean(wd_rep[orbit],axis=0)
                for r_idx,blend in [(0,1.0),(1,0.92),(2,0.45)]:
                    if r_idx<len(rings):
                        r_ids=rings[r_idx]
                        wd_rep[r_ids]=wd_rep[r_ids]*(1.0-blend)+c_shift*blend
            self.warp_delta[:]=wd_rep[self.weld]
        self.apply_mask()

    def apply_mask(self):
        self.fit=self.positions()
        self.fit_n,self.jac=normals(self.fit,self.base.tri,self.base.n,self.base.p,cache=self._grad_cache)
        self._geom_ver+=1

    def apply_mask_fast(self):
        """Ultra-fast (~2 ms) geometry + normal update for 60 FPS interactive node/slider dragging."""
        prev_sn=self.surface_normals()
        self.fit=self.positions()
        new_sn=self.surface_normals()
        self.fit_n=unit(self.fit_n+new_sn-prev_sn).astype(F32)
        self._geom_ver+=1

    def _base_without_sculpt(self):
        eff=(self.protect*self.mask)[:,None]
        out=self.base.p+self.warp_delta*(eff*self.cfg['strength'])
        nd=self.face_node_delta()
        if nd is not None:
            out=out+nd*(self.sculpt_guard*self.mask)[:,None]
        return out.astype(F32)

    def positions_pre_final(self):
        eff=(self.protect*self.mask)[:,None]
        eff_s=(self.sculpt_guard*self.mask)[:,None]
        nd=self.face_node_delta()
        sc=self.sculpt if nd is None else (self.sculpt+nd)
        out=(self.base.p+self.warp_delta*(eff*self.cfg['strength'])+sc*eff_s).astype(F32)
        # Keep the hidden inner eye-socket pole (ring[0]) synced with the eyelid rim so it never lags behind
        if getattr(self,'eye_sockets',None):
            delta_rep=(out[self.representative]-self.base.p[self.representative])
            for sock in self.eye_sockets.values():
                rings=sock['rings']
                if len(rings)>=3:
                    rim=np.concatenate([rings[1],rings[2]])
                    rim_d=delta_rep[rim].mean(axis=0)
                    p0=int(rings[0][0])
                    m0=(self.weld==p0)
                    out[m0]=self.base.p[m0]+rim_d
        return out

    def compute_eye_transform(self, centers, base_tree=None):
        """Authoritative eyeball shift & scale matching eyelid rim + canthus corners + Sims eye nodes.
        Works identically whether auto_fit is True OR False (Face Nodes ALWAYS move eyeballs with the socket!).
        Used identically by viewport preview, GLB export, and GTA VI binary injection.
        Returns (eye_shifts_pre, eye_shifts_final, eye_scales).
        """
        manual=self.cfg.get('eye_offset') or {}
        base_scale=float(manual.get('scale',1.0))
        auto_fit=bool(manual.get('auto_fit',True))
        if auto_fit:
            track_delta=(self.positions_pre_final()-self.base.p).astype(np.float64)
        else:
            # Manual eye placement: still track all Sims Face Node adjustments around the eye socket!
            nd=self.face_node_delta()
            track_delta=(nd*(self.sculpt_guard*self.mask)[:,None]).astype(np.float64) if nd is not None else None
        track_delta_rep=track_delta[self.representative] if track_delta is not None else None
        bt=None
        eye_shifts_pre={}
        eye_shifts_final={}
        eye_scales={}
        for side in ('L','R'):
            eye_cfg=self.get_face_node(f'{side} Eye') if f'{side} Eye' in self._face_nodes_meta_map else {'scale':0.0,'tilt':0.0,'radius':1.0}
            eye_node_sc=float(eye_cfg['scale'])
            eye_node_tl=float(eye_cfg['tilt'])
            if track_delta is not None:
                sock=getattr(self,'eye_sockets',{}).get(side)
                if sock and len(sock['rings'])>=3:
                    rim=np.concatenate([sock['rings'][1],sock['rings'][2]])
                    # Subtract pure concentric scale & canthal tilt rotation around eyeball center so
                    # scaling/tilting the eye reshapes lids cleanly without drifting the eyeball!
                    rim_d=track_delta_rep[rim].copy()
                    if abs(eye_node_sc)>=1e-6 or abs(eye_node_tl)>=1e-4:
                        meta_e=self._face_nodes_meta_map[f'{side} Eye']
                        rm=float(np.clip(eye_cfg['radius'],0.45,1.85))
                        rad=meta_e['default_radius']*rm
                        u=np.clip(meta_e['geo_dist'][rim]/rad,0.0,1.0)
                        w_e=((1.0-u*u)**2).astype(np.float64)
                        eff_s_rep=(self.sculpt_guard*self.mask)[self.representative][rim].astype(np.float64)[:,None]
                        rel_rim=self.base.p[self.representative][rim].astype(np.float64)-meta_e['base_pos'][None,:]
                        if abs(eye_node_tl)>=1e-4:
                            rim_d-=self._tilt_disp(rel_rim,eye_node_tl,side,w_e)*eff_s_rep
                        if abs(eye_node_sc)>=1e-6:
                            rim_d-=rel_rim*(eye_node_sc*0.55*w_e[:,None]*eff_s_rep)
                    rim_mean=rim_d.mean(axis=0)
                    # Anchor vertical eye height primarily to inner+outer canthus corners so
                    # Upper/Lower Lid hooding opens/closes lids cleanly around a stable eyeball,
                    # while X spacing & Z depth track the full 70-vert eyelid rim!
                    in_m=self._face_nodes_meta_map.get(f'{side} Eye Inner')
                    out_m=self._face_nodes_meta_map.get(f'{side} Eye Outer')
                    if in_m is not None and out_m is not None:
                        c_in=track_delta[in_m['v_idx']].copy()
                        c_out=track_delta[out_m['v_idx']].copy()
                        if abs(eye_node_sc)>=1e-6 or abs(eye_node_tl)>=1e-4:
                            meta_e=self._face_nodes_meta_map[f'{side} Eye']
                            rm=float(np.clip(eye_cfg['radius'],0.45,1.85))
                            rad=meta_e['default_radius']*rm
                            for c_arr,cm in ((c_in,in_m),(c_out,out_m)):
                                u_c=min(1.0,float(meta_e['geo_dist'][cm['w_idx']])/rad)
                                w_c=(1.0-u_c*u_c)**2
                                es_c=float((self.sculpt_guard*self.mask)[cm['v_idx']])
                                rel_c=self.base.p[cm['v_idx']].astype(np.float64)-meta_e['base_pos']
                                if abs(eye_node_tl)>=1e-4:
                                    c_arr-=self._tilt_disp(rel_c[None,:],eye_node_tl,side,np.array([w_c]))[0]*es_c
                                if abs(eye_node_sc)>=1e-6:
                                    c_arr-=rel_c*(eye_node_sc*0.55*w_c*es_c)
                        c_mean=0.5*(c_in+c_out)
                        auto_s=np.array([rim_mean[0],0.65*c_mean[1]+0.35*rim_mean[1],rim_mean[2]],np.float64)
                    else:
                        auto_s=rim_mean
                else:
                    if bt is None: bt=base_tree if base_tree is not None else cKDTree(self.base.p)
                    d,ix=bt.query(centers[side],k=8)
                    auto_s=np.average(track_delta[ix],axis=0,weights=1.0/np.maximum(d,5e-4)**2)
            else:
                auto_s=np.zeros(3,np.float64)
            man_s=np.asarray(manual.get(side,[0.0,0.0,0.0]),np.float64)
            eye_shifts_pre[side]=auto_s+man_s
            c_final=self.apply_final_xform(np.asarray(centers[side],np.float64)+eye_shifts_pre[side])
            eye_shifts_final[side]=c_final-np.asarray(centers[side],np.float64)
            # Couple Sims whole-eye node Size/Puff directly to eyeball radius so lids & eyeball scale together!
            eye_scales[side]=float(np.clip(base_scale*(1.0+eye_node_sc*0.55),0.65,1.50))
        return eye_shifts_pre,eye_shifts_final,eye_scales

    def final_head_xform(self):
        xf=self.cfg.get('final_head_xform') or {}
        pos=np.asarray(xf.get('position',[0.0,0.0,0.0]),np.float64)
        rot=np.asarray(xf.get('rotation',[0.0,0.0,0.0]),np.float64)
        sc=xf.get('scale',1.0)
        if np.ndim(sc)==0: sc=np.array([float(sc)]*3,np.float64)
        else: sc=np.asarray(sc,np.float64)
        return pos,rot,sc

    def has_final_head_xform(self):
        pos,rot,sc=self.final_head_xform()
        return bool(np.linalg.norm(pos)>1e-7 or np.linalg.norm(rot)>1e-5 or np.max(np.abs(sc-1.0))>1e-5)

    def head_xform_pivot(self):
        end=float(self.base.p[:,1].min()); top=float(self.base.p[:,1].max())
        return np.array([0.0,end+(top-end)*0.545,0.015],np.float64)

    def apply_final_xform(self,pts,weight=None):
        pos,rot,sc=self.final_head_xform()
        p64=np.asarray(pts,np.float64)
        if np.linalg.norm(pos)<=1e-7 and np.linalg.norm(rot)<=1e-5 and np.max(np.abs(sc-1.0))<=1e-5:
            return p64
        pivot=self.head_xform_pivot()
        R=Rotation.from_euler('xyz',rot,degrees=True).as_matrix()
        out=((p64-pivot)*sc)@R.T+pivot+pos
        if weight is not None:
            w=np.asarray(weight,np.float64)[:,None]
            return p64+(out-p64)*w
        return out

    def inverse_final_xform(self,pts,weight=None):
        pos,rot,sc=self.final_head_xform()
        p64=np.asarray(pts,np.float64)
        if np.linalg.norm(pos)<=1e-7 and np.linalg.norm(rot)<=1e-5 and np.max(np.abs(sc-1.0))<=1e-5:
            return p64
        pivot=self.head_xform_pivot()
        R=Rotation.from_euler('xyz',rot,degrees=True).as_matrix()
        if weight is None:
            return ((p64-pivot-pos)@R)/sc+pivot
        M=R*sc[None,:]
        w=np.asarray(weight,np.float64)
        I=np.eye(3,dtype=np.float64)[None,:,:]
        J=(1.0-w)[:,None,None]*I+w[:,None,None]*M[None,:,:]
        c_off=pivot+pos-pivot@M.T
        rhs=p64-w[:,None]*c_off[None,:]
        return np.linalg.solve(J,rhs[:,:,None])[:,:,0]

    def inverse_final_xform_delta(self,delta,weight=None):
        """Map a displacement from post-transform (fit) space into pre-transform (sculpt) space."""
        pos,rot,sc=self.final_head_xform()
        d64=np.asarray(delta,np.float64)
        if np.linalg.norm(pos)<=1e-7 and np.linalg.norm(rot)<=1e-5 and np.max(np.abs(sc-1.0))<=1e-5:
            return d64.astype(F32)
        R=Rotation.from_euler('xyz',rot,degrees=True).as_matrix()
        if weight is None:
            return ((d64@R)/sc).astype(F32)
        M=R*sc[None,:]
        w=np.asarray(weight,np.float64)
        I=np.eye(3,dtype=np.float64)[None,:,:]
        J=(1.0-w)[:,None,None]*I+w[:,None,None]*M[None,:,:]
        return np.linalg.solve(J,d64[:,:,None])[:,:,0].astype(F32)

    def transform_eye_points(self,eye_pts,centers,eye_shifts_pre,eye_scale=1.0):
        """Transform eyeball/eyecap vertices with eye offsets + head transform (keeping eyeballs spherical)."""
        out=np.asarray(eye_pts,np.float64).copy()
        left=np.linalg.norm(out-centers['L'],axis=1)<np.linalg.norm(out-centers['R'],axis=1)
        pos,rot,sc=self.final_head_xform()
        has_xf=self.has_final_head_xform()
        R=Rotation.from_euler('xyz',rot,degrees=True).as_matrix() if has_xf else np.eye(3,dtype=np.float64)
        sph_sc=float(np.cbrt(max(1e-6,sc[0]*sc[1]*sc[2]))) if has_xf else 1.0
        final_centers={}
        for side,sel in [('L',left),('R',~left)]:
            c_base=np.asarray(centers[side],np.float64)
            c_pre=c_base+np.asarray(eye_shifts_pre[side],np.float64)
            c_final=self.apply_final_xform(c_pre) if has_xf else c_pre
            final_centers[side]=c_final.astype(F32)
            s_side=float(eye_scale[side]) if isinstance(eye_scale,dict) else float(eye_scale)
            if sel.any():
                rel=out[sel]-c_base
                out[sel]=(rel*(s_side*sph_sc))@R.T+c_final
        return out.astype(F32),final_centers

    def positions(self):
        p=self.positions_pre_final()
        return self.apply_final_xform(p,weight=self.protect*self.mask).astype(F32)

    def surface_normals(self):
        t=self.base.tri;p=self.fit
        face=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        n=np.zeros_like(p)
        for col in t.T:np.add.at(n,col,face)
        return unit(n)

    def donor_transformed(self, pts_world=None):
        """Return Donor world positions transformed by head_xform (keeps Jason base mesh untouched)."""
        pts=self.donor if pts_world is None else pts_world
        if not self.has_final_head_xform():
            return np.asarray(pts,F32)
        spec=self.cfg['source_psr']
        loc=psr_inverse(pts,spec)
        loc_xf=self.apply_final_xform(loc)
        return place(loc_xf,spec)

    def donor_normals_transformed(self, world_n):
        """Transform world-space Donor normals by head_xform."""
        wn=np.asarray(world_n,F32)
        if not self.has_final_head_xform():
            return wn
        pos,rot,sc=self.final_head_xform()
        spec=self.cfg['source_psr']
        rot_s=Rotation.from_euler('xyz',spec['rotation'],degrees=True).as_matrix()
        scl_s=np.asarray(spec['scale'],np.float64)
        R_h=Rotation.from_euler('xyz',rot,degrees=True).as_matrix()
        # world -> source_local -> apply head_xform inverse-transpose -> world
        n_loc=(wn.astype(np.float64) @ rot_s) * scl_s
        n_xf=(n_loc / sc) @ R_h.T
        n_w=(n_xf / scl_s) @ rot_s.T
        return unit(n_w).astype(F32)

    def donor_tree(self, transformed=False):
        hx_pos,hx_rot,hx_sc=self.final_head_xform()
        key=(bool(transformed),
             tuple(self.cfg['source_psr']['position']),tuple(self.cfg['source_psr']['rotation']),tuple(self.cfg['source_psr']['scale']),
             tuple(self.cfg['target_psr']['position']),tuple(self.cfg['target_psr']['rotation']),tuple(self.cfg['target_psr']['scale']),
             tuple(hx_pos.tolist()) if transformed else (0.,0.,0.),
             tuple(hx_rot.tolist()) if transformed else (0.,0.,0.),
             tuple(hx_sc.tolist()) if transformed else (1.,1.,1.))
        if getattr(self,'_donor_tree_cache',None) is not None and self._donor_tree_cache[0]==key:
            return self._donor_tree_cache[1],self._donor_tree_cache[2],self._donor_tree_cache[3]
        donor_local=psr_inverse(self.donor,self.cfg['source_psr']).astype(F32)
        t_spec=self.cfg['target_psr']; s_spec=self.cfg['source_psr']
        rot_t=Rotation.from_euler('xyz',t_spec['rotation'],degrees=True).as_matrix().astype(F32)
        rot_s=Rotation.from_euler('xyz',s_spec['rotation'],degrees=True).as_matrix().astype(F32)
        dn_world=unit((self.target.n/np.asarray(t_spec['scale'],F32)) @ rot_t.T)
        donor_n=unit((dn_world @ rot_s) * np.asarray(s_spec['scale'],F32)).astype(F32)
        if transformed and self.has_final_head_xform():
            donor_local=self.apply_final_xform(donor_local).astype(F32)
            R_h=Rotation.from_euler('xyz',hx_rot,degrees=True).as_matrix().astype(F32)
            donor_n=unit((donor_n/hx_sc.astype(F32)) @ R_h.T).astype(F32)
        if len(donor_local)>200000:
            step=max(1,len(donor_local)//200000)
            donor_local=np.ascontiguousarray(donor_local[::step],F32)
            donor_n=np.ascontiguousarray(donor_n[::step],F32)
        tree=cKDTree(donor_local,leafsize=32)
        self._donor_tree_cache=(key,tree,donor_local,donor_n)
        return tree,donor_local,donor_n

    def project_to_donor(self, q_pts, q_n, max_dist=0.018, normal_min=0.25, tangent_blend=0.25, transformed=False):
        """Normal-aware point-to-plane projection onto the Donor surface preserving topology flow."""
        tree,donor_pts,donor_n=self.donor_tree(transformed=transformed)
        ds,ii=tree.query(q_pts,k=10)
        cand_p=donor_pts[ii]
        cand_n=donor_n[ii]
        ndot=np.sum(cand_n*q_n[:,None,:],axis=2)
        w=np.maximum(ndot-normal_min,0.0)/(np.maximum(ds,1e-4)**2)
        w_sum=w.sum(axis=1)
        valid=w_sum>1e-8
        delta=np.zeros_like(q_pts,F32)
        if not valid.any():
            return delta,np.zeros(len(q_pts),F32)
        wn=w[valid]/w_sum[valid,None]
        surf_p=(cand_p[valid]*wn[:,:,None]).sum(axis=1)
        surf_n=unit((cand_n[valid]*wn[:,:,None]).sum(axis=1))
        min_d=ds[valid,0]
        conf=(1.0-ramp(min_d,max_dist*0.55,max_dist)).astype(F32)
        raw=surf_p-q_pts[valid]
        # Decompose into orthogonal surface projection + controlled tangential slide
        proj_n=np.sum(raw*surf_n,axis=1)[:,None]*surf_n
        proj_t=raw-proj_n
        delta[valid]=(proj_n+proj_t*float(tangent_blend))*conf[:,None]
        out_conf=np.zeros(len(q_pts),F32)
        out_conf[valid]=conf
        return delta,out_conf

    def _landmark_targets_rep(self):
        """Return (rep_indices, target_positions_in_source_local) for all paired landmarks."""
        anchors=self.cfg.get('landmarks',[])
        if not anchors:
            return np.empty(0,np.int32),np.empty((0,3),np.float64)
        spec=self.cfg['source_psr']
        t_spec=self.cfg['target_psr']
        base_rep=self.base.p[self.representative].astype(np.float64)
        srcs=np.asarray([a['source'] for a in anchors],np.float64)
        tgts_raw=np.asarray([a['target'] for a in anchors],np.float64)
        tgts=psr_inverse(place(tgts_raw,t_spec),spec)
        _,ids=self._rep_tree.query(srcs)
        # Preserve sub-vertex offset between landmark click and nearest welded vertex
        adj_tgts=tgts-(srcs-base_rep[ids])
        return ids.astype(np.int32),adj_tgts.astype(np.float64)

    def topo_conform(self, strength=0.85, smoothness=0.35, max_dist=0.018, iterations=4,
                     protect_eyes_lips=True, respect_mask=True, pin_landmarks=True):
        """Wrap4D-style coarse-to-fine landmark-guided Laplacian conform onto Donor surface."""
        n_rep=len(self.representative)
        base_rep=self.base.p[self.representative].astype(np.float64)
        w_vert=self.sculpt_guard.astype(np.float64).copy()
        if respect_mask:
            w_vert*=self.mask
        w_rep=np.zeros(n_rep,np.float64)
        np.maximum.at(w_rep,self.weld,w_vert)
        if not (w_rep>1e-4).any():
            return 0

        # Eye-socket & lip surface-projection guard:
        # Donor's filled eye surface NEVER pulls Jason's inner eye-socket gap (Rings 0-1) shut!
        surf_guard=np.ones(n_rep,np.float64)
        if protect_eyes_lips:
            anchors=self.cfg.get('landmarks',[])
            guarded=[np.asarray(a['source'],np.float64) for a in anchors
                     if any(s in a['name'].lower() for s in ('lip','mouth'))]
            if guarded:
                surf_guard*=ramp(cKDTree(guarded).query(base_rep)[0],0.004,0.012).astype(np.float64)
            if self.eye_sockets:
                for sock in self.eye_sockets.values():
                    for r_idx,w_val in [(0,0.0),(1,0.0),(2,0.15),(3,0.60)]:
                        if r_idx<len(sock['rings']):
                            surf_guard[sock['rings'][r_idx]]=np.minimum(surf_guard[sock['rings'][r_idx]],w_val)
            else:
                eye_g=[np.asarray(a['source'],np.float64) for a in anchors if 'eye' in a['name'].lower()]
                if eye_g:
                    surf_guard*=ramp(cKDTree(eye_g).query(base_rep)[0],0.004,0.012).astype(np.float64)

        # Landmark anchor constraints (hard/strong pins so mesh conforms RELATIVE to all landmarks!)
        lm_w_arr=np.zeros(n_rep,np.float64)
        lm_rhs=np.zeros((n_rep,3),np.float64)
        lm_ids=np.empty(0,np.int32)
        eye_inner_set=set()
        if protect_eyes_lips and self.eye_sockets:
            for sock in self.eye_sockets.values():
                for r_idx in (0,1):
                    if r_idx<len(sock['rings']):
                        eye_inner_set.update(int(v) for v in sock['rings'][r_idx])
        if pin_landmarks:
            lm_ids,lm_tgts=self._landmark_targets_rep()
            for idx,tpos in zip(lm_ids,lm_tgts):
                if int(idx) in eye_inner_set:
                    continue
                if w_rep[idx]>0.05:
                    w_l=25.0*w_rep[idx]
                    lm_w_arr[idx]+=w_l
                    lm_rhs[idx]+=w_l*tpos

        start_pos=self.positions_pre_final()[self.representative].astype(np.float64).copy()
        pos=start_pos.copy()
        # Preserve differential Laplacian detail relative to current RBF-warped shape
        ref=start_pos.copy()
        base_wrapped=self._base_without_sculpt()
        # Lock collar boundary and any Geo-Masked-out regions cleanly in place
        lock_w=np.where(w_rep<0.05,50.0,0.0)
        lock_rhs=lock_w[:,None]*start_pos

        t_weld=self.weld[self.base.tri]
        def welded_normals(p_rep):
            fn=np.cross(p_rep[t_weld[:,1]]-p_rep[t_weld[:,0]],p_rep[t_weld[:,2]]-p_rep[t_weld[:,0]])
            vn=np.zeros_like(p_rep)
            for col in t_weld.T:np.add.at(vn,col,fn)
            return unit(vn).astype(F32)

        step_scale=float(np.clip(strength,0.0,1.0))
        stiff_scale=0.35+2.2*float(np.clip(smoothness,0.0,1.0))
        md=float(max(0.005,max_dist))
        # 4 coarse-to-fine stiffness stages: landmarks drive global alignment first, then fine surface detail hugs Donor
        stages=[
            (18.0*stiff_scale, 0.25, md*1.65),
            (6.0*stiff_scale,  0.60, md*1.30),
            (2.2*stiff_scale,  1.00, md*1.00),
            (0.8*stiff_scale,  1.35, md*0.78),
        ]
        LtL=self._lap_ltl
        LtL_ref=LtL@ref
        eye_scale=float((self.cfg.get('eye_offset') or {}).get('scale',1.0))
        for lam,sw,stage_md in stages:
            n_cur=welded_normals(pos)
            d_proj,conf=self.project_to_donor(pos.astype(F32),n_cur,max_dist=stage_md,normal_min=0.20,tangent_blend=0.15)
            target_p=pos+d_proj.astype(np.float64)
            w_s=(sw*conf*w_rep*surf_guard).astype(np.float64)
            if len(lm_ids):
                w_s[lm_ids]*=0.05
            # Preserve Jason's original eye-socket gap relative to each eye's interpolated orbital center!
            gap_w=np.zeros(n_rep,np.float64)
            gap_rhs=np.zeros((n_rep,3),np.float64)
            if protect_eyes_lips and self.eye_sockets:
                for sock in self.eye_sockets.values():
                    c_base=sock['center']
                    rings=sock['rings']
                    orbit=np.concatenate([rings[3],rings[4]]) if len(rings)>4 else rings[-1]
                    # Interpolate eye center from the Donor-fitted outer orbital rings
                    c_new=c_base+np.mean(pos[orbit]-base_rep[orbit],axis=0)
                    for r_idx,gw in [(0,60.0),(1,35.0),(2,8.0)]:
                        if r_idx<len(rings):
                            r_ids=rings[r_idx]
                            w_here=gw*w_rep[r_ids]
                            rel_t=c_new+(base_rep[r_ids]-c_base)*eye_scale
                            gap_w[r_ids]+=w_here
                            gap_rhs[r_ids]+=w_here[:,None]*rel_t
            diag_w=w_s+lm_w_arr+lock_w+gap_w
            A=(lam*LtL+diags(diag_w,format='csr')).tocsc()
            B=(lam*LtL_ref+w_s[:,None]*target_p+lm_rhs+lock_rhs+gap_rhs)
            pos=spsolve(A,B)

        final_rep=(start_pos+(pos-start_pos)*(step_scale*w_rep[:,None])).astype(F32)
        final_full=final_rep[self.weld]
        self.sculpt[:]=(final_full-base_wrapped)*self.sculpt_guard[:,None]
        self.apply_mask()
        return int((np.linalg.norm(final_rep-start_pos.astype(F32),axis=1)>1e-5).sum())

    def fit_eye_gap(self, eye_centers=None, eye_scale=None):
        """Re-seat Jason's original eye-socket gap topology smoothly around the current eyeball centers."""
        if not self.eye_sockets:
            return 0
        n_rep=len(self.representative)
        base_rep=self.base.p[self.representative].astype(np.float64)
        start_pos=self.positions_pre_final()[self.representative].astype(np.float64).copy()
        base_wrapped=self._base_without_sculpt()
        sc=float(eye_scale if eye_scale is not None else (self.cfg.get('eye_offset') or {}).get('scale',1.0))

        gap_w=np.zeros(n_rep,np.float64)
        gap_rhs=np.zeros((n_rep,3),np.float64)
        in_eye=np.zeros(n_rep,bool)
        for side,sock in self.eye_sockets.items():
            c_base=sock['center']
            rings=sock['rings']
            orbit=np.concatenate([rings[3],rings[4]]) if len(rings)>4 else rings[-1]
            c_new=self.inverse_final_xform(eye_centers[side]) if (eye_centers and side in eye_centers) else (c_base+np.mean(start_pos[orbit]-base_rep[orbit],axis=0))
            for r in rings:
                in_eye[r]=True
            for r_idx,gw in [(0,40.0),(1,22.0),(2,6.0),(3,1.0)]:
                if r_idx<len(rings):
                    r_ids=rings[r_idx]
                    rel_t=c_new+(base_rep[r_ids]-c_base)*sc
                    gap_w[r_ids]+=gw
                    gap_rhs[r_ids]+=gw*rel_t
        # Keep the rest of the head locked to its current shape while eye rings blend smoothly
        stay_w=np.where(in_eye,0.0,30.0)
        stay_rhs=stay_w[:,None]*start_pos
        lam=3.5
        A=(lam*self._lap_ltl+diags(gap_w+stay_w,format='csr')).tocsc()
        B=(lam*(self._lap_ltl@start_pos)+gap_rhs+stay_rhs)
        pos=spsolve(A,B).astype(F32)
        final_full=pos[self.weld]
        eff_s=self.sculpt_guard*self.mask
        keep=eff_s>0.02
        new_sc=self.sculpt.copy()
        new_sc[keep]=(final_full[keep]-base_wrapped[keep])/eff_s[keep,None]
        self.sculpt[:]=new_sc
        self.apply_mask()
        return int(in_eye.sum())

    def fix_spikes(self, threshold_mm=1.6, stretch_limit=1.95, iterations=4):
        """Detect and relax irregular single-vertex displacement / edge-stretch spikes without melting clean features."""
        n_rep=len(self.representative)
        base_rep=self.base.p[self.representative].astype(np.float64)
        pre_full=self.positions_pre_final()
        pos_rep=pre_full[self.representative].astype(np.float64).copy()
        base_wrapped=self._base_without_sculpt()
        guard_rep=np.zeros(n_rep,np.float64)
        np.maximum.at(guard_rep,self.weld,self.sculpt_guard)

        # Protect inner eye-socket poles from being treated as spikes
        eye_poles=set()
        if getattr(self,'eye_sockets',None):
            for sock in self.eye_sockets.values():
                if sock['rings']:
                    eye_poles.update(int(v) for v in sock['rings'][0])

        # Precompute welded edge list and base edge lengths for stretch-ratio check
        t_w=self.weld[self.base.tri]
        e=np.vstack((t_w[:,[0,1]],t_w[:,[1,2]],t_w[:,[2,0]]))
        e=np.unique(np.sort(e,axis=1),axis=0)
        ea,eb=e[:,0],e[:,1]
        base_elen=np.maximum(np.linalg.norm(base_rep[ea]-base_rep[eb],axis=1),1e-4)

        thr=float(threshold_mm)/1000.0
        fixed_mask=np.zeros(n_rep,bool)
        for _ in range(int(max(1,iterations))):
            disp=pos_rep-base_rep
            avg_disp=self.neighbors@disp
            resid=np.linalg.norm(disp-avg_disp,axis=1)

            cur_elen=np.linalg.norm(pos_rep[ea]-pos_rep[eb],axis=1)
            ratio=cur_elen/base_elen
            max_stretch=np.ones(n_rep,np.float64)
            np.maximum.at(max_stretch,ea,ratio)
            np.maximum.at(max_stretch,eb,ratio)

            bad=(guard_rep>0.05) & ((resid>thr) | ((max_stretch>stretch_limit) & (resid>thr*0.45)))
            if eye_poles:
                for ep in eye_poles: bad[ep]=False
            if not bad.any():
                break
            fixed_mask|=bad
            # Smoothly pull flagged spike vertices toward their 1-ring displacement average
            blend=np.clip((resid[bad]-thr*0.35)/(thr*0.9+1e-6),0.45,0.92)*guard_rep[bad]
            pos_rep[bad]=base_rep[bad]+disp[bad]*(1.0-blend[:,None])+avg_disp[bad]*blend[:,None]

        if not fixed_mask.any():
            return 0
        final_full=pos_rep[self.weld].astype(F32)
        eff_s=self.sculpt_guard*self.mask
        keep=eff_s>0.02
        new_sc=self.sculpt.copy()
        new_sc[keep]=(final_full[keep]-base_wrapped[keep])/eff_s[keep,None]
        self.sculpt[:]=new_sc
        self.apply_mask()
        return int(fixed_mask.sum())

    def transform_teeth_points(self, teeth_pts, base_tree=None):
        """Transform teeth vertices with auto mouth-warp fit + manual teeth_offset + Head+Eyes transform."""
        pts=np.asarray(teeth_pts,np.float64)
        pre_delta=(self.positions_pre_final()-self.base.p).astype(np.float64)
        cfg=self.cfg.get('teeth_offset') or {}
        auto_fit=bool(cfg.get('auto_fit',True))
        man_pos=np.asarray(cfg.get('position',[0.0,0.0,0.0]),np.float64)
        t_scale=float(cfg.get('scale',1.0))

        out=pts.copy()
        if auto_fit:
            bt=base_tree if base_tree is not None else cKDTree(self.base.p)
            ty_lo=float(pts[:,1].min()); ty_hi=float(pts[:,1].max()); ty_mid=0.5*(ty_lo+ty_hi)
            tz_f=float(pts[:,2].max())
            up_pts=np.array([[0.0,ty_mid+0.007,tz_f+0.012],[0.014,ty_mid+0.005,tz_f+0.008],[-0.014,ty_mid+0.005,tz_f+0.008]],np.float64)
            lo_pts=np.array([[0.0,ty_mid-0.006,tz_f+0.008],[0.014,ty_mid-0.005,tz_f+0.004],[-0.014,ty_mid-0.005,tz_f+0.004]],np.float64)
            def _mouth_shift(anchors):
                ds,ix=bt.query(anchors,k=8)
                w=1.0/np.maximum(ds,5e-4)**2
                w/=w.sum(axis=1,keepdims=True)
                return (pre_delta[ix]*w[:,:,None]).sum(axis=1).mean(axis=0)
            up_s=_mouth_shift(up_pts)
            lo_s=_mouth_shift(lo_pts)
            t_blend=np.clip((pts[:,1]-(ty_mid-0.006))/0.014,0.0,1.0)[:,None]
            out=out+lo_s*(1.0-t_blend)+up_s*t_blend

        center=out.mean(axis=0)
        if abs(t_scale-1.0)>1e-5:
            out=(out-center)*t_scale+center
        out=out+man_pos
        if self.has_final_head_xform():
            out=self.apply_final_xform(out)
        return out.astype(F32)

    def smile_pose(self, weight=1.0):
        """Apply a clean FACS smile + jaw-open expression to inspect teeth alignment."""
        w=float(np.clip(weight,0.0,1.0))
        if w<=1e-4:
            return self.fit.copy()
        names=self.base_glb.doc['meshes'][0]['extras']['targetNames']
        name_to_idx={n:i for i,n in enumerate(names)}
        recipe=[
            ('face_079_l_lipcorner_puller', 0.85),
            ('face_080_r_lipcorner_puller', 0.85),
            ('face_016_r_upperlip_raiser',  0.60),
            ('face_017_l_upperlip_raiser',  0.60),
            ('face_077_l_lowerlip_depressor', 0.60),
            ('face_078_r_lowerlip_depressor', 0.60),
            ('face_036_jaw_open_mid',       0.45),
        ]
        out=self.fit.copy()
        targets=self.base_glb.prim['targets']
        for bname,bw in recipe:
            idx_t=name_to_idx.get(bname)
            if idx_t is None: continue
            v_idx,delta=morph(self.base_glb,targets[idx_t]['POSITION'])
            out[v_idx]+=np.einsum('nij,nj->ni',self.jac[v_idx],delta)*(bw*w)
        return out

    def stroke_surface(self,ids,alpha,mode):
        # Combine duplicate hits at seams and mirrored brush overlaps once per dab.
        welded_alpha=np.zeros(len(self.representative),F32)
        np.maximum.at(welded_alpha,self.weld[ids],alpha)
        eff_s=self.sculpt_guard*self.mask
        alpha=welded_alpha[self.weld]*eff_s
        sel=alpha>0
        if not sel.any():return
        w_xf=self.protect*self.mask
        if mode in ('Smooth','Relax'):
            pos=self.fit[self.representative]
            delta=(self.neighbors@pos-pos)[self.weld[sel]]
            if mode=='Relax':
                n=self.fit_n[self.representative][self.weld[sel]];delta-=np.sum(delta*n,axis=1)[:,None]*n
        elif mode in ('Inflate','Deflate'):
            direction=1 if mode=='Inflate' else -1
            delta=self.fit_n[self.representative][self.weld[sel]]*(.0015*direction)
        elif mode=='Conform':
            # Blend vertex coordinates directly toward the aligned (and head-transformed) Donor surface.
            tree,donor_pts,_=self.donor_tree(transformed=True)
            w_ids,inv=np.unique(self.weld[sel],return_inverse=True)
            q_pts=self.fit[self.representative[w_ids]]
            ds,ii=tree.query(q_pts,k=4)
            w=1.0/np.maximum(ds,1e-4)
            w/=w.sum(axis=1,keepdims=True)
            target=(donor_pts[ii]*w[:,:,None]).sum(axis=1)
            delta=(target-q_pts)[inv]
        elif mode in ('Topo Fit','Topo Conform'):
            # Landmark-anchored normal-aware projection + differential topology smoothing
            w_ids,inv=np.unique(self.weld[sel],return_inverse=True)
            pos_rep=self.fit[self.representative]
            q_pts=pos_rep[w_ids]
            q_n=self.fit_n[self.representative[w_ids]]
            d_proj,_=self.project_to_donor(q_pts,q_n,max_dist=0.025,normal_min=0.20,tangent_blend=0.18,transformed=True)
            # Smooth differential deformation (sculpt offset) rather than melting base facial features
            diff_rep=(self.sculpt*eff_s[:,None])[self.representative]
            lap_diff=(self.neighbors@diff_rep-diff_rep)[w_ids]
            step_rep=d_proj+lap_diff*0.30
            # Keep landmark vertices locked to their paired Donor targets instead of sliding off!
            lm_ids,lm_tgts=self._landmark_targets_rep()
            if len(lm_ids):
                if self.has_final_head_xform():
                    lm_tgts=self.apply_final_xform(lm_tgts)
                lm_map={int(li):t for li,t in zip(lm_ids,lm_tgts)}
                for k,wid in enumerate(w_ids):
                    t_lm=lm_map.get(int(wid))
                    if t_lm is not None:
                        step_rep[k]=(t_lm.astype(F32)-q_pts[k])
            delta=step_rep[inv]
        elif mode=='To Base':
            # Blend vertex coordinates directly back toward unmodified base mesh (even with final_head_xform active).
            delta=self.base.p[sel]-self.fit[sel]
            delta_pre=self.inverse_final_xform_delta(delta,weight=w_xf[sel])
            a_raw=welded_alpha[self.weld[sel]]
            self.sculpt[sel]+=(delta_pre/np.maximum(eff_s[sel],0.02)[:,None])*a_raw[:,None]
            self.fit=self.positions()
            return
        elif mode=='Restore':
            a_raw=welded_alpha[self.weld[sel]]
            self.sculpt[sel]+=(-self.sculpt[sel])*a_raw[:,None]
            self.fit=self.positions()
            return
        else:raise ValueError(f'Unknown sculpt brush: {mode}')
        delta_pre=self.inverse_final_xform_delta(delta,weight=w_xf[sel])
        a_raw=welded_alpha[self.weld[sel]]
        self.sculpt[sel]+=(delta_pre/np.maximum(eff_s[sel],0.02)[:,None])*(a_raw*eff_s[sel])[:,None]
        self.fit=self.positions()

    def expression(self,index):
        t=self.base_glb.prim['targets'][index]['POSITION']
        idx,delta=morph(self.base_glb,t)
        out=self.fit.copy()
        out[idx]+=np.einsum('nij,nj->ni',self.jac[idx],delta)
        return out


def morph(g,index):
    a=g.doc['accessors'][index]
    if 'sparse' not in a: return np.arange(a['count']),g.array(index)
    sp=a['sparse']; ix=sp['indices']; v=sp['values']
    from mesh import TYPES
    idx=np.frombuffer(g.view(ix['bufferView']),TYPES[ix['componentType']],sp['count'],ix.get('byteOffset',0))
    d=np.frombuffer(g.view(v['bufferView']),'<f4',sp['count']*3,v.get('byteOffset',0)).reshape(-1,3)
    return idx,d


def skeleton(g):
    nodes=g.doc['nodes']; parent={c:i for i,n in enumerate(nodes) for c in n.get('children',[])}
    world={}
    def visit(i):
        if i not in world:
            n=nodes[i]; local=np.eye(4)
            if 'matrix' in n: local=np.array(n['matrix']).reshape(4,4).T
            else:
                local[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix() @ np.diag(n.get('scale',[1]*3))
                local[:3,3]=n.get('translation',[0]*3)
            world[i]=visit(parent[i]) @ local if i in parent else local
        return world[i]
    for i in range(len(nodes)): visit(i)
    return world,parent


def retarget_rig(g,project,eye_centers):
    world,parent=skeleton(g); nodes=g.doc['nodes']; delta={}
    base=project.base.p
    tree=cKDTree(base)
    local_names=('FB_','EarRig_','EarJaw_','BM_L_Cheek','BM_R_Cheek','BM_Chin','BM_Occipitalis')
    def displacement(p):
        ds,ii=tree.query(p,k=8); w=1/np.maximum(ds,.0005)**2
        return np.average(project.fit[ii]-base[ii],axis=0,weights=w)
    _,eye_shift,_=project.compute_eye_transform(eye_centers,base_tree=tree)
    for i,n in enumerate(nodes):
        name=n.get('name',''); p=world[i][:3,3]
        if name.startswith(local_names):
            side='L' if '_L_' in name else 'R' if '_R_' in name else None
            eye=side and any(t in name.lower() for t in ['eyeball','iris','pupil'])
            delta[i]=eye_shift[side] if eye and side in eye_shift else displacement(p)
    for i in range(len(nodes)):
        d=delta.get(i,np.zeros(3)); par=parent.get(i); pd=delta.get(par,np.zeros(3))
        if np.linalg.norm(d-pd)>1e-10:
            step=np.linalg.solve(world[par][:3,:3],d-pd) if par is not None else d-pd
            nodes[i]['translation']=(np.array(nodes[i].get('translation',[0,0,0]))+step).tolist()
    for sk in g.doc.get('skins',[]):
        matrices=g.array(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
        for k,i in enumerate(sk['joints']):
            if i in delta: matrices[k,:3,3]-=matrices[k,:3,:3]@delta[i]
    return eye_shift
