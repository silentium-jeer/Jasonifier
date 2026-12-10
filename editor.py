import copy
import gc
import json
import os
import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import ttk, filedialog, simpledialog, messagebox, colorchooser

import numpy as np
from PIL import Image, ImageTk

from mesh import GLB, Surface, load_surface, ROOT, F32, camera, render, raster, interp, unit, wireframe
from wrap import Project, place, psr_inverse, skeleton, cKDTree, Rotation, relative
from materials import transfer, compose, write_assets, load_eye_rgba, recolor_eye_texture
import gizmo as gz
import game_inject as gi
import asset_extract as ae
import workspace_ui as ui

JASON_TEMPLATE=ROOT/'base/template_jason.jsnf'
LUCIA_TEMPLATE=ROOT/'base/lucia/template.lsnf'

TOOLS=[('Inspect','Inspect','I'),('Face Nodes','Face Nodes','N'),
       ('Align Gizmo','Align Donor','G'),('Landmarks','Pair landmarks','L'),
       ('Sculpt / Mix','Sculpt brush','B'),('Geo Mask','Geometry brush','M'),
       ('Tex Mask','Texture brush','T')]
NODE_GROUP_COLORS={
    'skull':'#d2a8ff','brow':'#56d4dd','eye':'#7ee787','nose':'#ffd166',
    'mouth':'#ff7b72','cheek':'#79c0ff','jaw':'#a5d6ff','ear':'#d2a8ff',
}
NODE_FILTER_GROUPS={
    'All':None,'Brows':('brow','skull'),'Eyes':('eye',),'Nose':('nose',),
    'Mouth':('mouth',),'Cheeks':('cheek',),'Jaw':('jaw',),'Ears':('ear',),
}
SCULPT_OPS=['Topo Fit','Conform','To Base','Smooth','Relax','Grab','Inflate','Deflate','Restore']
MASK_OPS=['Add','Subtract','Smooth','Erase']
EYE_PRESETS=[
    ('Default',None),
    ('Blue',(68,132,204)),
    ('Ice Blue',(122,184,232)),
    ('Green',(68,142,88)),
    ('Hazel',(144,122,64)),
    ('Amber',(188,116,42)),
    ('Brown',(110,68,38)),
    ('Dark',(62,38,22)),
    ('Grey',(128,140,148)),
]


def combo(parent, values, initial, changed=None):
    v=tk.StringVar(value=initial)
    box=ttk.Combobox(parent,textvariable=v,values=values,state='readonly')
    box.pack(fill='x',pady=2)
    def on_sel(e):
        box.selection_clear()
        if changed:changed()
    box.bind('<<ComboboxSelected>>',on_sel)
    return v,box


class Editor:
    def __init__(self,root,path):
        self.root=root;ui.style(root);self.settings=ui.prefs()
        root.geometry(self.settings.get('geometry',f'{min(1480,root.winfo_screenwidth()-60)}x{min(890,root.winfo_screenheight()-110)}'))
        root.minsize(900,580)
        self.project=Project(path);self.undo=[];self.redo=[];self.dirty=False
        self.angles=[0.,0.];self.zoom=1.;self.pan=np.zeros(2);self.views=[];self.pending=None
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='JasonifierPreview')
        self.generation=0;self.job=None;self.wanted=False;self.job_timer=None;self.deferred=None
        self.recovery_timer=None;self.settle_timer=None;self.material_timer=None
        self.moving=False;self.selected_view=None
        self.cache=None;self.color=None;self.normal=None;self.after_draw=None;self.drag=None
        self.view_frames=[];self.canvas_imgs=[None,None];self.photos=[None,None]
        self.buffers=[];self.depths=[None,None]
        self.left_cache=None;self.left_photo_key=None
        self.right_cache=None;self.right_photo_key=None
        self._geom_ver=0
        self.node_screen={};self.node_hover=None;self.node_drag=None;self.node_readout=None
        self.node_selected=tk.StringVar(value='Nose Tip')
        self.node_mirror=tk.BooleanVar(value=True)
        self.node_labels=tk.BooleanVar(value=False)
        self.node_filter=tk.StringVar(value='All')
        self.node_slider_dragging=False;self.node_slider_saved=None;self._syncing_node_ui=False
        self.brush_cursor=None;self.grab_data=None;self.live_shade=False
        self.orbit_at=None;self.cam_mode=None;self.inspect_drag=None
        self.strength_dragging=False;self.strength_saved=None
        self.gizmo_mode=tk.StringVar(value='move')
        self.gizmo_target=tk.StringVar(value='target_psr')
        self.eye_mirror_x=tk.BooleanVar(value=True)
        self.eye_slider_side=tk.StringVar(value='both')
        self.eye_slider_dragging=False;self.eye_slider_saved=None;self._syncing_eye_ui=False
        self.eye_base_rgba=None;self.eye_color_swatch=None
        self._live_tex_timer=None
        self._stroke_layer_idx=None;self._stroke_mask=None
        self.gizmo_geoms=[None,None];self.gizmo_hover=[None,None]
        self.gizmo_drag=None;self.gizmo_saved=None;self.gizmo_readout=None
        self.donor_proxy_pts=None
        self.mark_screen=[{},{}];self.mark_hover=None;self.mark_drag=None
        self.mark_mirror=tk.BooleanVar(value=True);self.mark_labels=tk.BooleanVar(value=False)
        self.proxy_tree=None
        self.status=tk.StringVar(value='');self.side=tk.StringVar(value='Wrapped')
        self.display=tk.StringVar(value='Lit');self.show_marks=tk.BooleanVar(value=False)
        self.overlay_alpha=tk.DoubleVar(value=0.45)
        self.xray=tk.BooleanVar(value=False)
        self.xray_depth=tk.DoubleVar(value=50.0)

        # Menu bar
        menu=tk.Menu(root);root.config(menu=menu)
        filemenu=tk.Menu(menu,tearoff=False);menu.add_cascade(label='Project',menu=filemenu)
        for label,cb in [('New from donor…',self.new),('Open project (.jsnf / .lsnf)…',self.open),('Save',self.save),
                         ('Save as…',self.save_as),('Export fitted GLBs and maps…',self.export),
                         ('Inject into GTA VI…',self.inject_game),('Restore GTA VI backup…',self.restore_game_backup),
                         ('Extract / Refresh GTA VI base assets…',self.extract_game_assets)]:
            filemenu.add_command(label=label,command=cb)
        self.recent_menu=tk.Menu(filemenu,tearoff=False);filemenu.add_cascade(label='Recent projects',menu=self.recent_menu)
        edit=tk.Menu(menu,tearoff=False);menu.add_cascade(label='Edit',menu=edit)
        edit.add_command(label='Undo    Ctrl+Z',command=lambda:self.restore(False))
        edit.add_command(label='Redo    Ctrl+Y',command=lambda:self.restore(True))
        root.bind('<Control-s>',lambda _:self.save())
        root.bind('<Control-z>',lambda _:self.restore(False))
        root.bind('<Control-y>',lambda _:self.restore(True))
        root.bind('<Control-Shift-Z>',lambda _:self.restore(True))
        view=tk.Menu(menu,tearoff=False);menu.add_cascade(label='View',menu=view)
        for label,cb in [('Frame both views    F',self.front),('Front    1',lambda:self.preset(0)),
                         ('Three-quarter    2',lambda:self.preset(35)),('Left profile    3',lambda:self.preset(90)),
                         ('Right profile    4',lambda:self.preset(-90)),('Back    5',lambda:self.preset(180)),
                         ('Toggle Overlay    O',self.toggle_overlay),('Toggle X-Ray topo    Z',self.toggle_xray),
                         ('Cycle display    V',self.cycle_display),
                         ('Focus active viewport    Tab',self.focus_view)]:
            view.add_command(label=label,command=cb)
        help_menu=tk.Menu(menu,tearoff=False);menu.add_cascade(label='Help',menu=help_menu)
        help_menu.add_command(label='Controls and shortcuts    F1',command=self.help)
        root.protocol('WM_DELETE_WINDOW',self.close)

        # Top toolbar
        top=ttk.Frame(root,padding=(10,6));top.pack(fill='x')
        ttk.Label(top,text='Jasonifier',font=('Segoe UI Semibold',15),foreground=ui.ACCENT).pack(side='left',padx=(0,14))
        for values,var,w in [(['Wrapped','Template','Overlay'],self.side,11),
                             (['Lit','Clay','Base color','Normals','Geometry mask','Texture mask'],self.display,14)]:
            b=ttk.Combobox(top,textvariable=var,values=values,width=w,state='readonly');b.pack(side='left',padx=3)
            b.bind('<<ComboboxSelected>>',lambda e,b=b:(b.selection_clear(),self.views[0].focus_set(),self.draw()))
        ttk.Separator(top,orient='vertical').pack(side='left',fill='y',padx=6,pady=2)
        for label,cb in [('Front',lambda:self.preset(0)),('3/4',lambda:self.preset(35)),('Side',lambda:self.preset(90)),('Frame',self.front)]:
            ttk.Button(top,text=label,command=cb,style='Small.TButton').pack(side='left',padx=2)
        ttk.Checkbutton(top,text='Landmarks',variable=self.show_marks,command=self.draw).pack(side='left',padx=(8,4))
        ttk.Checkbutton(top,text='X-Ray (Z)',variable=self.xray,command=self._on_xray_toggle).pack(side='left',padx=(4,4))
        ttk.Button(top,text='Inject to Game…',command=self.inject_game,style='Active.TButton').pack(side='right',padx=(4,0))
        ttk.Button(top,text='Export…',command=self.export).pack(side='right')
        ttk.Button(top,text='Save',command=self.save,style='Accent.TButton').pack(side='right',padx=4)
        ttk.Button(top,text='Redo',command=lambda:self.restore(True),width=5,style='Small.TButton').pack(side='right',padx=1)
        ttk.Button(top,text='Undo',command=lambda:self.restore(False),width=5,style='Small.TButton').pack(side='right',padx=1)

        # Main workspace
        body=ttk.Panedwindow(root,orient='horizontal');body.pack(fill='both',expand=True)
        panes=ttk.Frame(body);body.add(panes,weight=1)
        self.panes=panes
        for i,title in enumerate(['Jason','Donor']):
            container=ttk.Frame(panes,style='Viewport.TFrame');container.pack(side='left',fill='both',expand=True)
            self.view_frames.append(container)
            head=ttk.Frame(container,padding=(10,4),style='Header.TFrame');head.pack(fill='x')
            ttk.Label(head,text=title,style='Header.TLabel').pack(side='left')
            ttk.Button(head,text='Focus',width=6,style='Small.TButton',command=lambda i=i:self.focus_view(i)).pack(side='right')
            cv=tk.Canvas(container,bg='#23272d',width=380,height=500,highlightthickness=0);cv.pack(fill='both',expand=True)
            self.views.append(cv)
            cv.bind('<Configure>',lambda _:self.schedule())
            cv.bind('<Enter>',lambda e,i=i:setattr(self,'hover_view',i))
            # Camera bindings: Right-drag orbits, Shift+Right or Middle pans, Ctrl+Right zooms, Alt+Left orbits
            cv.bind('<Button-3>',self.start_orbit)
            cv.bind('<Shift-Button-3>',self.start_pan)
            cv.bind('<Control-Button-3>',self.start_zoom_drag)
            cv.bind('<B3-Motion>',self.cam_motion)
            cv.bind('<Shift-B3-Motion>',self.pan_drag)
            cv.bind('<Control-B3-Motion>',self.zoom_drag)
            cv.bind('<ButtonRelease-3>',self.end_cam)
            cv.bind('<Button-2>',self.start_pan)
            cv.bind('<Shift-Button-2>',self.start_pan)
            cv.bind('<Alt-Button-2>',self.start_pan)
            cv.bind('<B2-Motion>',self.pan_drag)
            cv.bind('<Shift-B2-Motion>',self.pan_drag)
            cv.bind('<Alt-B2-Motion>',self.pan_drag)
            cv.bind('<ButtonRelease-2>',self.end_cam)
            cv.bind('<Double-Button-2>',lambda _:self.front())
            cv.bind('<Alt-Button-1>',self.start_orbit)
            cv.bind('<Alt-B1-Motion>',self.orbit)
            cv.bind('<Alt-ButtonRelease-1>',self.end_cam)
            cv.bind('<MouseWheel>',self.wheel)
            # Tool bindings
            cv.bind('<Button-1>',lambda e,i=i:self.press(e,i))
            cv.bind('<B1-Motion>',lambda e,i=i:self.stroke(e,i))
            cv.bind('<ButtonRelease-1>',lambda e:self.release())
            cv.bind('<Motion>',lambda e,i=i:self.cursor_ring(e,i))
            cv.bind('<Leave>',self.hide_ring)

        # Inspector sidebar
        panel=ttk.Frame(body,width=326,padding=8);body.add(panel,weight=0)
        book=ttk.Notebook(panel);book.pack(fill='both',expand=True)
        self.book=book;tabs=[ui.ScrollingTab(book) for _ in range(4)]
        self.tabs=tabs
        fit,mat,rig,teeth_tab=[t.content for t in tabs]
        for tab,name in zip(tabs,['Fit','Material','Rig / Eyes','Teeth']):book.add(tab,text=name)
        book.bind('<<NotebookTabChanged>>',self._on_tab_changed)

        # Fit tab: Tool selector grid
        self.label(fit,'Tool')
        self.tool=tk.StringVar(value='Inspect')
        self.tool_buttons={}
        tgrid=ttk.Frame(fit);tgrid.pack(fill='x',pady=(2,4))
        for idx,(short,full,key) in enumerate(TOOLS):
            b=ttk.Button(tgrid,text=f'{short} ({key})',style='Small.TButton',
                         command=lambda t=full:self.choose_tool(t))
            b.grid(row=idx//2,column=idx%2,sticky='ew',padx=2,pady=2)
            self.tool_buttons[full]=b
        tgrid.columnconfigure(0,weight=1,uniform='tool');tgrid.columnconfigure(1,weight=1,uniform='tool')

        context=ttk.Frame(fit);context.pack(fill='x')
        self.point_panel=ttk.Frame(context);self.brush_panel=ttk.Frame(context)
        self.align_panel=ttk.Frame(context);self.inspect_panel=ttk.Frame(context)
        self.nodes_panel=ttk.Frame(context)
        ttk.Label(self.inspect_panel,
                  text='Left-drag to orbit, middle-drag to pan, wheel to zoom. Click face to inspect vertex skin weights.',
                  wraplength=266,style='Muted.TLabel').pack(anchor='w',pady=6)
        self.inspect_panel.pack(fill='x')

        # Sims-style Face Nodes panel (direct 3D anatomical facial sculpting)
        npnl=self.nodes_panel
        self.label(npnl,'Face Nodes (Sims Mode)')
        ttk.Label(npnl,
                  text='Drag pins on the 3D face (Front=W/H, Side=Depth). Shift+Drag/Wheel = Size/Puff. Ctrl+Drag/Wheel = Canthal Tilt / Angle. Right-click = Reset.',
                  wraplength=266,style='Muted.TLabel').pack(anchor='w',pady=(0,4))
        nf_row=ttk.Frame(npnl);nf_row.pack(fill='x',pady=2)
        ttk.Label(nf_row,text='Region:').pack(side='left',padx=(0,6))
        self.node_filter_box=ttk.Combobox(nf_row,textvariable=self.node_filter,values=list(NODE_FILTER_GROUPS.keys()),state='readonly',width=11)
        self.node_filter_box.pack(side='left',fill='x',expand=True)
        self.node_filter_box.bind('<<ComboboxSelected>>',lambda e:(self.node_filter_box.selection_clear(),self._on_node_filter_change()))
        ns_row=ttk.Frame(npnl);ns_row.pack(fill='x',pady=2)
        ttk.Label(ns_row,text='Node:').pack(side='left',padx=(0,6))
        self.node_combo=ttk.Combobox(ns_row,textvariable=self.node_selected,values=[],state='readonly',width=16)
        self.node_combo.pack(side='left',fill='x',expand=True)
        self.node_combo.bind('<<ComboboxSelected>>',lambda e:(self.node_combo.selection_clear(),self._sync_node_ui(),self._redraw_face_nodes_only()))
        nc_row=ttk.Frame(npnl);nc_row.pack(fill='x',pady=(3,2))
        ttk.Checkbutton(nc_row,text='Mirror L↔R',variable=self.node_mirror).pack(side='left')
        ttk.Checkbutton(nc_row,text='Show labels',variable=self.node_labels,command=self._redraw_face_nodes_only).pack(side='right')
        self.node_active_lbl=tk.StringVar(value='0 nodes modified')
        ttk.Label(npnl,textvariable=self.node_active_lbl,foreground=ui.ACCENT,font=('Segoe UI',8)).pack(anchor='w',pady=(1,3))
        self.node_vars={
            'x':tk.DoubleVar(value=0.0),'y':tk.DoubleVar(value=0.0),'z':tk.DoubleVar(value=0.0),
            'tilt':tk.DoubleVar(value=0.0),'scale':tk.DoubleVar(value=0.0),'radius':tk.DoubleVar(value=1.0),
        }
        self.node_lbls={}
        for key,lbl,lo,hi in [
            ('x','Width / Out (X)',-25.0,25.0),
            ('y','Height / Up (Y)',-25.0,25.0),
            ('z','Depth / Forward (Z)',-25.0,25.0),
            ('tilt','Tilt / Canthal (°)',-25.0,25.0),
            ('scale','Size / Puff',-0.55,0.85),
            ('radius','Falloff Radius',0.45,1.80),
        ]:
            r_hdr=ttk.Frame(npnl);r_hdr.pack(fill='x',pady=(4,0))
            ttk.Label(r_hdr,text=lbl).pack(side='left')
            lv=tk.StringVar(value='0.0 mm' if key in ('x','y','z') else ('0.0°' if key=='tilt' else ('0%' if key=='scale' else '100%')))
            self.node_lbls[key]=lv
            ttk.Label(r_hdr,textvariable=lv,foreground=ui.ACCENT).pack(side='right')
            sc=ttk.Scale(npnl,from_=lo,to=hi,variable=self.node_vars[key],
                         command=lambda v,k=key:self._on_node_slider_slide(k,v))
            sc.pack(fill='x',pady=(0,2))
            sc.bind('<ButtonPress-1>',self._on_node_slider_press)
            sc.bind('<ButtonRelease-1>',self._on_node_slider_release)
        nbtns=ttk.Frame(npnl);nbtns.pack(fill='x',pady=(8,2))
        for c,(lbl,cb) in enumerate([('Reset Node',self._reset_selected_node),('Reset All',self._reset_all_nodes),('Bake',self._bake_nodes)]):
            ttk.Button(nbtns,text=lbl,command=cb,style='Small.TButton').grid(row=0,column=c,sticky='ew',padx=2)
            nbtns.columnconfigure(c,weight=1,uniform='nb')

        # Align Gizmo panel (3D Move / Rotate / Scale gimbals)
        al=self.align_panel
        self.label(al,'3D Transform Gizmo')
        gbar=ttk.Frame(al);gbar.pack(fill='x',pady=2)
        self.gizmo_buttons={}
        for c,(mode_id,lbl) in enumerate([('move','Move (G)'),('rotate','Rotate (R)'),('scale','Scale (S)')]):
            b=ttk.Button(gbar,text=lbl,style='Small.TButton',command=lambda m=mode_id:self.set_gizmo_mode(m))
            b.grid(row=0,column=c,sticky='ew',padx=2)
            gbar.columnconfigure(c,weight=1,uniform='gz')
            self.gizmo_buttons[mode_id]=b
        tbar=ttk.Frame(al);tbar.pack(fill='x',pady=(4,2))
        ttk.Label(tbar,text='Target:').grid(row=0,column=0,sticky='w',padx=(0,4))
        for idx,(key,lbl) in enumerate([('target_psr','Donor'),('head_xform','Head + Eyes'),('eyes_both','Both Eyes'),('eye_L','L Eye'),('eye_R','R Eye')]):
            r,c=(0,idx+1) if idx<2 else (1,idx-2)
            ttk.Radiobutton(tbar,text=lbl,variable=self.gizmo_target,value=key,command=self._on_gizmo_target_change).grid(row=r,column=c,sticky='w',padx=3,pady=1)
        ttk.Checkbutton(al,text='Mirror L↔R X when moving single eye',variable=self.eye_mirror_x).pack(anchor='w',pady=(2,0))
        ttk.Label(al,text='Drag RGB arrows, rings, or gold center handle in viewport. Drag outside to orbit. Hold Shift to snap/uniform.',
                  wraplength=266,style='Muted.TLabel').pack(anchor='w',pady=3)
        self._slider_for_var(al,'Overlay opacity',self.overlay_alpha,0.0,1.0,self.schedule)
        abar=ttk.Frame(al);abar.pack(fill='x',pady=(6,2))
        for c,(lbl,cb) in enumerate([('Auto-Fit Donor',self.autofit_donor),('Numeric…',self._gizmo_numeric)]):
            ttk.Button(abar,text=lbl,command=cb,style='Small.TButton').grid(row=0,column=c,sticky='ew',padx=2)
            abar.columnconfigure(c,weight=1,uniform='ab')
        self.psr_readout=tk.StringVar(value='')
        ttk.Label(al,textvariable=self.psr_readout,style='Muted.TLabel',font=('Consolas',8)).pack(anchor='w',pady=(4,0))

        # Landmark panel (Wrap4D-style synced pins & custom landmarks)
        point=self.point_panel
        self.mark_header=tk.StringVar(value='Landmarks (click to add, drag pins)')
        ttk.Label(point,textvariable=self.mark_header,font=('Segoe UI',10,'bold')).pack(anchor='w',pady=(9,2))
        self.landmark=tk.StringVar(value='')
        self.landbox=ttk.Combobox(point,textvariable=self.landmark,values=[],state='readonly')
        ml_wrap=ttk.Frame(point);ml_wrap.pack(fill='x',pady=(2,4))
        ml_sb=ttk.Scrollbar(ml_wrap,orient='vertical')
        self.mark_list=tk.Listbox(ml_wrap,height=8,exportselection=False,bg=ui.FIELD,fg=ui.TEXT,
                                  selectbackground='#29594c',selectforeground='white',
                                  highlightthickness=1,highlightbackground=ui.EDGE,highlightcolor=ui.ACCENT,
                                  borderwidth=0,font=('Segoe UI',9),activestyle='none',yscrollcommand=ml_sb.set)
        ml_sb.configure(command=self.mark_list.yview)
        ml_sb.pack(side='right',fill='y');self.mark_list.pack(side='left',fill='both',expand=True)
        self.mark_list.bind('<<ListboxSelect>>',self._on_mark_list_select)
        self.mark_list.bind('<Double-Button-1>',lambda _:self.pick_existing())
        bar=ttk.Frame(point);bar.pack(fill='x',pady=2)
        for idx,(title,cb) in enumerate([('+ Add Custom',self.quick_new_point),('+ Named…',self.new_point),('Replace',self.pick_existing),('Rename',self.rename_point)]):
            st='Active.TButton' if idx==0 else 'Small.TButton'
            ttk.Button(bar,text=title,command=cb,style=st).grid(row=idx//2,column=idx%2,sticky='ew',padx=2,pady=2)
        bar.columnconfigure(0,weight=1,uniform='mk');bar.columnconfigure(1,weight=1,uniform='mk')
        row=ttk.Frame(point);row.pack(fill='x',pady=2)
        for c,(title,cb) in enumerate([('‹ Prev',lambda:self.step_point(-1)),('Next ›',lambda:self.step_point(1)),('Delete',self.remove_point)]):
            ttk.Button(row,text=title,command=cb,style='Small.TButton').grid(row=0,column=c,sticky='ew',padx=2)
            row.columnconfigure(c,weight=1,uniform='mknav')
        ttk.Checkbutton(point,text='Mirror L↔R (auto-pair & drag)',variable=self.mark_mirror).pack(anchor='w',pady=(4,0))
        ttk.Checkbutton(point,text='Show all landmark labels',variable=self.mark_labels,command=self._redraw_all_marks).pack(anchor='w',pady=1)
        self.advance=tk.BooleanVar(value=False)
        ttk.Checkbutton(point,text='Advance after Replace',variable=self.advance).pack(anchor='w',pady=1)
        ttk.Label(point,text='Click Jason (anywhere off a pin) then Donor to add a custom landmark. Drag any pin to adjust. Del removes.',
                  wraplength=266,style='Muted.TLabel').pack(anchor='w',pady=(4,0))

        # Brush panel
        brush=self.brush_panel
        self.label(brush,'Brush')
        self.operation=tk.StringVar(value='Smooth')
        self.operation.trace_add('write',lambda *_:self._sync_op_buttons())
        self.op_grid=ttk.Frame(brush);self.op_grid.pack(fill='x',pady=2)
        self.op_buttons={}
        self._build_op_buttons(SCULPT_OPS)
        self.brush_tip=tk.StringVar(value='Drag on Jason to sculpt. Shift smooths, Ctrl inverts.')
        ttk.Label(brush,textvariable=self.brush_tip,wraplength=266,style='Muted.TLabel').pack(fill='x',pady=3)
        self.radius=self.slider(brush,'Radius (screen pixels)',4,120,38,self._on_radius_change)
        self.flow=self.slider(brush,'Strength',.01,1,.3)
        self.label(brush,'Falloff')
        self.falloff,_=combo(brush,['Soft edge','Firm edge','Hard edge'],'Soft edge',self._on_radius_change)
        self.symmetric=tk.BooleanVar(value=False)
        ttk.Checkbutton(brush,text='Mirror across centerline (X)',variable=self.symmetric).pack(anchor='w',pady=(4,0))
        ttk.Checkbutton(brush,text='X-Ray see & sculpt through (Z)',variable=self.xray,command=self._on_xray_toggle).pack(anchor='w',pady=(2,0))
        xr_row=ttk.Frame(brush);xr_row.pack(fill='x',pady=(4,0))
        ttk.Label(xr_row,text='X-Ray reach').pack(side='left')
        self.xray_depth_lbl=tk.StringVar()
        def _show_xrd(*_):
            v=self.xray_depth.get()
            self.xray_depth_lbl.set('Full' if v>=119.5 else f'{v:.0f} mm')
        self.xray_depth.trace_add('write',_show_xrd);_show_xrd()
        ttk.Label(xr_row,textvariable=self.xray_depth_lbl,foreground=ui.ACCENT).pack(side='right')
        ttk.Scale(brush,from_=10.0,to=120.0,variable=self.xray_depth,command=lambda _:self.schedule() if self.xray.get() else None).pack(fill='x')
        self.mask_actions=ttk.Frame(brush)
        self.tex_layer_frame=ttk.Frame(self.mask_actions)
        ttk.Label(self.tex_layer_frame,text='Mask target layer').pack(anchor='w',pady=(4,0))
        self.tex_layer_var,self.tex_layer_box=combo(self.tex_layer_frame,[],'',self._on_tex_layer_combo)
        mbar=ttk.Frame(self.mask_actions);mbar.pack(fill='x',pady=(4,2))
        for c,(lbl,val) in enumerate([('Fill 100%',1.0),('Clear 0%',0.0),('Invert',-1.0)]):
            ttk.Button(mbar,text=lbl,style='Small.TButton',command=lambda v=val:self._fill_active_mask(v)).grid(row=0,column=c,sticky='ew',padx=2)
            mbar.columnconfigure(c,weight=1,uniform='ma')
        ttk.Button(self.mask_actions,text='Toggle Mask / Lit Blend (V)',command=self._toggle_mask_preview,style='Small.TButton').pack(fill='x',pady=(2,2))
        ttk.Button(brush,text='Transform Head + Eyes (3D Gizmo)',command=self.open_head_gizmo,style='Active.TButton').pack(fill='x',pady=(6,2))
        ttk.Button(brush,text='Toggle Donor Overlay (O)',command=self.toggle_overlay,style='Small.TButton').pack(fill='x',pady=(2,2))

        # Alignment & live morph strength
        ttk.Separator(fit).pack(fill='x',pady=(12,0))
        self.label(fit,'Alignment & Morph')
        self.strength_var=tk.DoubleVar(value=float(self.project.cfg.get('strength',1.0)))
        srow=ttk.Frame(fit);srow.pack(fill='x',pady=(4,0))
        ttk.Label(srow,text='Global morph strength').pack(side='left')
        self.strength_lbl=tk.StringVar(value=f"{self.strength_var.get():.0%}")
        ttk.Label(srow,textvariable=self.strength_lbl,foreground=ui.ACCENT).pack(side='right')
        sscale=ttk.Scale(fit,from_=0.0,to=1.0,variable=self.strength_var,command=self._on_strength_slide)
        sscale.pack(fill='x',pady=(0,6))
        sscale.bind('<Button-1>',self._on_strength_press,add='+')
        sscale.bind('<ButtonRelease-1>',self._on_strength_release,add='+')
        ttk.Button(fit,text='Template position / rotation / scale…',command=lambda:self.transform('source_psr')).pack(fill='x',pady=2)
        ttk.Button(fit,text='Donor position / rotation / scale…',command=lambda:self.transform('target_psr')).pack(fill='x',pady=2)

        # Iterative Topology-Preserving Conform to Donor
        ttk.Separator(fit).pack(fill='x',pady=(12,0))
        self.label(fit,'Conform to Donor Topo')
        self.conform_strength=self.slider(fit,'Conform strength',0.05,1.0,0.85)
        self.conform_smooth=self.slider(fit,'Topo smoothness',0.0,1.0,0.35)
        self.conform_dist=self.slider(fit,'Search radius (mm)',5,40,18)
        self.conform_protect=tk.BooleanVar(value=True)
        self.conform_use_mask=tk.BooleanVar(value=True)
        ttk.Checkbutton(fit,text='Keep eye gap & inner lips',variable=self.conform_protect).pack(anchor='w',pady=(4,0))
        ttk.Checkbutton(fit,text='Respect Geo Mask',variable=self.conform_use_mask).pack(anchor='w',pady=1)
        ttk.Button(fit,text='Conform to Topo',command=self.run_topo_conform,style='Active.TButton').pack(fill='x',pady=(6,2))
        cbar=ttk.Frame(fit);cbar.pack(fill='x',pady=(0,2))
        ttk.Button(cbar,text='Fix Spikes',command=self.run_fix_spikes,style='Small.TButton').grid(row=0,column=0,sticky='ew',padx=2)
        ttk.Button(cbar,text='Reset Sculpt',command=self.reset_sculpt,style='Small.TButton').grid(row=0,column=1,sticky='ew',padx=2)
        cbar.columnconfigure(0,weight=1,uniform='cf');cbar.columnconfigure(1,weight=1,uniform='cf')

        # Sculpt-Safe Head + Eyes Transform (usable anytime via 3D Gizmo or sliders; neck stays welded)
        ttk.Separator(fit).pack(fill='x',pady=(12,0))
        self.label(fit,'Head + Eyes Transform (Sculpt-Safe)')
        ttk.Label(fit,text='Move, rotate & scale the head + eyes at any time without breaking sculpting. Neck seam stays welded.',
                  wraplength=266,style='Muted.TLabel').pack(anchor='w',pady=(0,4))
        ttk.Button(fit,text='3D Gizmo: Move / Rotate / Scale',command=self.open_head_gizmo,style='Active.TButton').pack(fill='x',pady=(0,4))
        self._fx_syncing=False
        self._fx_undo_state=None
        self.fx_uniform=tk.BooleanVar(value=True)
        self.fx_vars={}
        self.fx_lbls={}
        fx_specs=[
            ('px','Move X (L/R)',-50.0,50.0,0.0,'mm'),
            ('py','Move Y (Up/Dn)',-50.0,50.0,0.0,'mm'),
            ('pz','Move Z (Fwd/Bk)',-50.0,50.0,0.0,'mm'),
            ('rx','Pitch (Tilt)',-45.0,45.0,0.0,'°'),
            ('ry','Yaw (Turn)',-45.0,45.0,0.0,'°'),
            ('rz','Roll (Cant)',-45.0,45.0,0.0,'°'),
            ('sx','Scale X (Width)',0.70,1.35,1.0,'x'),
            ('sy','Scale Y (Height)',0.70,1.35,1.0,'x'),
            ('sz','Scale Z (Depth)',0.70,1.35,1.0,'x'),
        ]
        for key,lbl,lo,hi,default,unit in fx_specs:
            if key=='sx':
                ttk.Checkbutton(fit,text='Uniform scale (lock X = Y = Z)',variable=self.fx_uniform).pack(anchor='w',pady=(4,1))
            r=ttk.Frame(fit);r.pack(fill='x',pady=(2,0))
            ttk.Label(r,text=lbl).pack(side='left')
            lv=tk.StringVar(value='')
            ttk.Label(r,textvariable=lv,foreground=ui.ACCENT).pack(side='right')
            v=tk.DoubleVar(value=default)
            scw=ttk.Scale(fit,from_=lo,to=hi,variable=v,command=lambda _v,k=key:self._on_final_xf_slide(k))
            scw.pack(fill='x',pady=(0,1))
            scw.bind('<Button-1>',self._on_final_xf_press,add='+')
            scw.bind('<ButtonRelease-1>',self._on_final_xf_release,add='+')
            self.fx_vars[key]=(v,unit)
            self.fx_lbls[key]=lv
        ttk.Button(fit,text='Reset Head Transform',command=self._reset_final_xf,style='Small.TButton').pack(fill='x',pady=(4,2))
        self._sync_final_xf_ui()

        # Material tab
        self.label(mat,'Layer stack (top layer first)')
        ll_wrap=ttk.Frame(mat);ll_wrap.pack(fill='x')
        ll_sb=ttk.Scrollbar(ll_wrap,orient='vertical')
        self.list=tk.Listbox(ll_wrap,height=7,exportselection=False,bg=ui.FIELD,fg=ui.TEXT,
                             selectbackground='#386152',selectforeground='white',
                             highlightthickness=1,highlightbackground=ui.EDGE,highlightcolor=ui.ACCENT,
                             borderwidth=0,font=('Segoe UI',10),activestyle='none',yscrollcommand=ll_sb.set)
        ll_sb.configure(command=self.list.yview)
        ll_sb.pack(side='right',fill='y');self.list.pack(side='left',fill='both',expand=True)
        self.list.bind('<Double-Button-1>',lambda _:self.edit_layer())
        self.list.bind('<<ListboxSelect>>',self._on_layer_list_select)
        bar=ttk.Frame(mat);bar.pack(fill='x',pady=4)
        for c,(title,cb) in enumerate([('↑',lambda:self.move(1)),('↓',lambda:self.move(-1)),('On/off',self.toggle),('Delete',self.delete_layer)]):
            ttk.Button(bar,text=title,command=cb,style='Small.TButton').grid(row=0,column=c,sticky='ew',padx=2)
            bar.columnconfigure(c,weight=1,uniform='ly')
        ttk.Button(mat,text='Paint Mask on Selected Layer (T)',command=self.paint_selected_layer_mask,style='Active.TButton').pack(fill='x',pady=(0,4))
        self.kind,_=combo(mat,['Donor color','HSL','Levels','Curves','Base image','Normal image'],'HSL')
        ttk.Button(mat,text='Add layer…',command=self.add_layer).pack(fill='x',pady=2)
        ttk.Button(mat,text='Edit selected layer…',command=self.edit_layer).pack(fill='x',pady=2)
        ttk.Button(mat,text='Export selected image layer…',command=self.export_layer).pack(fill='x',pady=2)
        ttk.Button(mat,text='Reload external edits',command=self.refresh_material).pack(fill='x',pady=2)
        self.label(mat,'Photoshop exchange')
        ttk.Button(mat,text='Save current base color PNG…',command=lambda:self.map_out(0)).pack(fill='x',pady=2)
        ttk.Button(mat,text='Save current tangent normal PNG…',command=lambda:self.map_out(1)).pack(fill='x',pady=2)
        self.light=self.slider(mat,'Light angle',-180,180,0,self.schedule)

        # Rig / Eyes tab
        self.label(rig,'Eye Positioning')
        self.eyes_visible=tk.BooleanVar(value=True)
        ttk.Checkbutton(rig,text='Show fitted eyes',variable=self.eyes_visible,command=self.draw).pack(anchor='w',pady=(2,2))
        self.eye_autofit=tk.BooleanVar(value=True)
        ttk.Checkbutton(rig,text='Auto-fit eyes to head warp',variable=self.eye_autofit,command=self._on_eye_autofit_toggle).pack(anchor='w',pady=(0,5))
        ttk.Button(rig,text='Move Eyes with 3D Gizmo',command=self.open_eye_gizmo,style='Active.TButton').pack(fill='x',pady=(0,6))
        eside=ttk.Frame(rig);eside.pack(fill='x',pady=(0,2))
        ttk.Label(eside,text='Adjust:').pack(side='left',padx=(0,6))
        for key,lbl in [('both','Both'),('L','Left'),('R','Right')]:
            ttk.Radiobutton(eside,text=lbl,variable=self.eye_slider_side,value=key,command=self._sync_eye_sliders).pack(side='left',padx=3)
        self.eye_x_var=tk.DoubleVar(value=0.0)
        self.eye_y_var=tk.DoubleVar(value=0.0)
        self.eye_z_var=tk.DoubleVar(value=0.0)
        self.eye_s_var=tk.DoubleVar(value=1.0)
        for axis_key,lbl,var,lo,hi,unit_s in [
            ('x','Spacing / X (mm)',self.eye_x_var,-25.0,25.0,' mm'),
            ('y','Height Y (mm)',self.eye_y_var,-25.0,25.0,' mm'),
            ('z','Depth Z (mm)',self.eye_z_var,-25.0,25.0,' mm'),
            ('s','Eye Size',self.eye_s_var,0.75,1.35,'%'),
        ]:
            row=ttk.Frame(rig);row.pack(fill='x',pady=(5,0))
            ttk.Label(row,text=lbl).pack(side='left')
            dvar=tk.StringVar()
            def _mk_show(v=var,dv=dvar,u=unit_s):
                def _show(*_):
                    val=v.get()
                    dv.set(f'{val:.0%}' if u=='%' else f'{val:+.1f}{u}')
                return _show
            fn=_mk_show();var.trace_add('write',fn);fn()
            ttk.Label(row,textvariable=dvar,foreground=ui.ACCENT).pack(side='right')
            sc=ttk.Scale(rig,from_=lo,to=hi,variable=var,command=lambda val,ax=axis_key:self._on_eye_slider_move(val,ax))
            sc.pack(fill='x')
            sc.bind('<Button-1>',self._on_eye_slider_press,add='+')
            sc.bind('<ButtonRelease-1>',self._on_eye_slider_release,add='+')
        ebtns=ttk.Frame(rig);ebtns.pack(fill='x',pady=(6,2))
        ttk.Button(ebtns,text='Fit Eye Gap to Eyes',command=self.fit_eye_gap_to_eyes,style='Small.TButton').grid(row=0,column=0,sticky='ew',padx=2)
        ttk.Button(ebtns,text='Reset Eyes',command=self.reset_eyes,style='Small.TButton').grid(row=0,column=1,sticky='ew',padx=2)
        ebtns.columnconfigure(0,weight=1,uniform='eb');ebtns.columnconfigure(1,weight=1,uniform='eb')

        ttk.Separator(rig).pack(fill='x',pady=(10,0))
        self.label(rig,'Eye Color (Iris)')
        ttk.Label(rig,text='Preview is approximate. Jason: native HSV preset. Lucia: iris diffuse RGB.',style='Muted.TLabel',wraplength=266).pack(fill='x')
        epgrid=ttk.Frame(rig);epgrid.pack(fill='x',pady=2)
        self.eye_preset_buttons={}
        for idx,(pname,prgb) in enumerate(EYE_PRESETS):
            b=ttk.Button(epgrid,text=pname,style='Small.TButton',command=lambda r=prgb:self.set_eye_preset(r))
            b.grid(row=idx//3,column=idx%3,sticky='ew',padx=2,pady=2)
            self.eye_preset_buttons[pname]=b
        for c in range(3):epgrid.columnconfigure(c,weight=1,uniform='ep')
        ccrow=ttk.Frame(rig);ccrow.pack(fill='x',pady=(4,2))
        self.eye_color_swatch=tk.Label(ccrow,text='  ',bg='#4484cc',width=3,relief='solid',bd=1)
        self.eye_color_swatch.pack(side='left',padx=(0,6),pady=2)
        ttk.Button(ccrow,text='Custom Iris Color…',command=self.pick_eye_color,style='Small.TButton').pack(side='left',fill='x',expand=True)
        self.eye_bright_var=tk.DoubleVar(value=1.0)
        self.eye_sat_var=tk.DoubleVar(value=1.0)
        for lbl,var,lo,hi in [('Iris brightness',self.eye_bright_var,0.4,1.8),('Iris saturation',self.eye_sat_var,0.0,2.0)]:
            row=ttk.Frame(rig);row.pack(fill='x',pady=(5,0))
            ttk.Label(row,text=lbl).pack(side='left')
            dvar=tk.StringVar()
            def _mk_cshow(v=var,dv=dvar):
                def _show(*_):dv.set(f'{v.get():.0%}')
                return _show
            fn=_mk_cshow();var.trace_add('write',fn);fn()
            ttk.Label(row,textvariable=dvar,foreground=ui.ACCENT).pack(side='right')
            sc=ttk.Scale(rig,from_=lo,to=hi,variable=var,command=self._on_eye_color_slide)
            sc.pack(fill='x')
            sc.bind('<Button-1>',self._on_eye_slider_press,add='+')
            sc.bind('<ButtonRelease-1>',self._on_eye_color_release,add='+')

        ttk.Separator(rig).pack(fill='x',pady=(10,0))
        self.label(rig,'Expression preview')
        search=tk.StringVar();ttk.Entry(rig,textvariable=search).pack(fill='x',pady=2)
        search.trace_add('write',lambda *_:self.posebox.configure(values=[n for n in self.poses if search.get().lower() in n.lower()]) if hasattr(self,'poses') else None)
        self.pose,self.posebox=combo(rig,[],'Neutral',self.schedule)
        self.poseweight=self.slider(rig,'Expression weight',0,1,1,self.schedule)
        self.info=tk.StringVar(value='Choose Inspect and click Jason to read the vertex weights.')
        ttk.Label(rig,textvariable=self.info,wraplength=266,justify='left').pack(fill='x',pady=8)

        # Teeth tab (auto-smile preview + teeth alignment)
        self.label(teeth_tab,'Teeth Preview & Alignment')
        ttk.Label(teeth_tab,text='Automatically opens Jason’s mouth in a smile so you can check and align teeth before injecting into GTA VI.',
                  wraplength=266,style='Muted.TLabel').pack(anchor='w',pady=(0,6))
        self.teeth_visible=tk.BooleanVar(value=True)
        ttk.Checkbutton(teeth_tab,text='Show teeth in viewport',variable=self.teeth_visible,command=self.schedule).pack(anchor='w',pady=2)
        self.teeth_smile=tk.BooleanVar(value=False)
        ttk.Checkbutton(teeth_tab,text='Auto Smile / Open Mouth preview',variable=self.teeth_smile,command=self.schedule).pack(anchor='w',pady=2)
        self.teeth_smile_w=self.slider(teeth_tab,'Smile open amount',0.0,1.0,0.85,self.schedule)
        ttk.Separator(teeth_tab).pack(fill='x',pady=(8,4))
        self.teeth_autofit=tk.BooleanVar(value=True)
        ttk.Checkbutton(teeth_tab,text='Auto-fit teeth to mouth warp',variable=self.teeth_autofit,command=self._on_teeth_autofit_toggle).pack(anchor='w',pady=(2,4))
        self._teeth_syncing=False
        self._teeth_undo_state=None
        self.teeth_vars={}
        self.teeth_lbls={}
        for key,lbl,lo,hi,default,unit in [
            ('px','Move X (L/R)',-20.0,20.0,0.0,'mm'),
            ('py','Move Y (Up/Dn)',-20.0,20.0,0.0,'mm'),
            ('pz','Move Z (Fwd/Bk)',-20.0,20.0,0.0,'mm'),
            ('sc','Teeth Scale',0.80,1.25,1.0,'x'),
        ]:
            r=ttk.Frame(teeth_tab);r.pack(fill='x',pady=(3,0))
            ttk.Label(r,text=lbl).pack(side='left')
            lv=tk.StringVar(value='')
            ttk.Label(r,textvariable=lv,foreground=ui.ACCENT).pack(side='right')
            v=tk.DoubleVar(value=default)
            scw=ttk.Scale(teeth_tab,from_=lo,to=hi,variable=v,command=lambda _v,k=key:self._on_teeth_slide(k))
            scw.pack(fill='x',pady=(0,1))
            scw.bind('<Button-1>',self._on_teeth_press,add='+')
            scw.bind('<ButtonRelease-1>',self._on_teeth_release,add='+')
            self.teeth_vars[key]=(v,unit)
            self.teeth_lbls[key]=lv
        ttk.Button(teeth_tab,text='Reset Teeth Position',command=self._reset_teeth,style='Small.TButton').pack(fill='x',pady=(6,2))

        # Footer status bar
        footer=ttk.Frame(root,padding=(12,5));footer.pack(fill='x')
        self.jobs=tk.StringVar(value='');ttk.Label(footer,textvariable=self.jobs,foreground=ui.ACCENT).pack(side='right',padx=6)
        ttk.Label(footer,textvariable=self.status,style='Muted.TLabel').pack(side='left')
        for t in tabs:t.attach()
        self._sync_tool_buttons()
        self.shortcuts();self.load_state()

    def _on_tab_changed(self, _e=None):
        idx=self.book.index('current')
        if hasattr(self,'teeth_smile'):
            want_smile=(idx==3)
            if want_smile:
                self.teeth_visible.set(True)
                self.teeth_smile.set(True)
                if self.side.get()=='Template':self.side.set('Wrapped')
                if self.display.get() in ('Geometry mask','Texture mask'):self.display.set('Lit')
                self.schedule()
            elif self.teeth_smile.get():
                self.teeth_smile.set(False)
                self.schedule()
        if 0<=idx<len(self.tabs):
            tab=self.tabs[idx]
            tab.refresh(reset_scroll=False)
            self.root.after_idle(lambda t=tab:t.refresh(reset_scroll=False))

    def _build_op_buttons(self, ops):
        for w in self.op_grid.winfo_children():w.destroy()
        self.op_buttons={}
        cols=3 if len(ops)>=5 else 2
        for c in range(3):
            self.op_grid.columnconfigure(c,weight=1 if c<cols else 0,uniform='op' if c<cols else '')
        for idx,op in enumerate(ops):
            b=ttk.Button(self.op_grid,text=op,style='Small.TButton',
                         command=lambda o=op:(self.operation.set(o),self.brush_hint()))
            b.grid(row=idx//cols,column=idx%cols,sticky='ew',padx=2,pady=2)
            self.op_buttons[op]=b
        self._sync_op_buttons()
        if hasattr(self,'tabs'):self.tabs[0].attach()

    def _sync_tool_buttons(self):
        cur=self.tool.get()
        for full,btn in self.tool_buttons.items():
            btn.configure(style='Active.TButton' if full==cur else 'Small.TButton')

    def _sync_op_buttons(self):
        cur=self.operation.get()
        for op,btn in self.op_buttons.items():
            btn.configure(style='Active.TButton' if op==cur else 'Small.TButton')
        if hasattr(self,'brush_tip'):self.brush_hint()

    def _on_radius_change(self):
        if self.brush_cursor and self.tool.get().endswith('brush'):
            self.paint_ring(*self.brush_cursor)

    def _on_strength_press(self, _e=None):
        self.strength_dragging=True
        self.strength_saved=self.state()

    def _on_strength_slide(self, val):
        v=float(val);self.strength_lbl.set(f'{v:.0%}')
        self.project.cfg['strength']=v
        self.project.apply_mask_fast();self._bump_geom()
        self.update_eyes()
        self.schedule()

    def _on_strength_release(self, _e=None):
        if self.strength_dragging and self.strength_saved is not None:
            self.strength_dragging=False
            self.undo=(self.undo+[self.strength_saved])[-32:];self.redo.clear()
            self.strength_saved=None;self.dirty=True;self.title();self.defer_recovery()
            self.project.apply_mask();self._bump_geom();self.update_eyes();self.cache=None
            self.schedule();self.schedule_material(300)

    def label(self,p,s):
        ttk.Label(p,text=s,font=('Segoe UI',10,'bold')).pack(anchor='w',pady=(9,2))

    def slider(self,p,label,lo,hi,value,cmd=None):
        v=tk.DoubleVar(value=value)
        return self._slider_for_var(p,label,v,lo,hi,cmd)

    def _slider_for_var(self,p,label,v,lo,hi,cmd=None):
        row=ttk.Frame(p);row.pack(fill='x',pady=(7,0));ttk.Label(row,text=label).pack(side='left')
        display=tk.StringVar();unit_str=' px' if 'pixels' in label else ' mm' if '(mm)' in label else '°' if 'angle' in label else ''
        def show(*_):
            val=v.get();display.set(f'{val:.0f}{unit_str}' if hi>1 else f'{val:.0%}')
        v.trace_add('write',show);show()
        ttk.Label(row,textvariable=display,foreground=ui.ACCENT).pack(side='right')
        ttk.Scale(p,from_=lo,to=hi,variable=v,command=lambda _:cmd() if cmd else None).pack(fill='x')
        return v

    def set_gizmo_mode(self, mode):
        if self.tool.get()=='Sculpt brush':
            self.gizmo_target.set('head_xform')
        self.gizmo_mode.set(mode)
        self._sync_gizmo_buttons()
        if self.tool.get()!='Align Donor':
            self.choose_tool('Align Donor')
        else:
            self.schedule()

    def _sync_gizmo_buttons(self):
        cur=self.gizmo_mode.get()
        for m,btn in self.gizmo_buttons.items():
            btn.configure(style='Active.TButton' if m==cur else 'Small.TButton')

    def _eye_offset_cfg(self):
        cfg=self.project.cfg.setdefault('eye_offset',{})
        cfg.setdefault('L',[0.0,0.0,0.0])
        cfg.setdefault('R',[0.0,0.0,0.0])
        cfg.setdefault('scale',1.0)
        cfg.setdefault('auto_fit',True)
        return cfg

    def _on_eye_autofit_toggle(self):
        self.checkpoint()
        on=bool(self.eye_autofit.get())
        self._eye_offset_cfg()['auto_fit']=on
        self.update_eyes();self._update_psr_readout();self.schedule()
        self.note('Auto-fit eyes ON (follows head warp).' if on else 'Auto-fit eyes OFF (manual gizmo/sliders only).')

    def _eye_color_cfg(self):
        cfg=self.project.cfg.setdefault('eye_color',{})
        cfg.setdefault('enabled',False)
        cfg.setdefault('iris_rgb',[68,132,204])
        cfg.setdefault('saturation',1.0)
        cfg.setdefault('brightness',1.0)
        return cfg

    def _is_eye_gizmo(self, key=None):
        k=key or self.gizmo_target.get()
        return k in ('eyes_both','eye_L','eye_R')

    def _is_head_gizmo(self, key=None):
        return (key or self.gizmo_target.get())=='head_xform'

    def _on_gizmo_target_change(self):
        if self._is_eye_gizmo():
            self.eyes_visible.set(True)
            if self.side.get()=='Overlay':self.side.set('Wrapped')
            if self.gizmo_mode.get()=='rotate':
                self.gizmo_mode.set('move');self._sync_gizmo_buttons()
        elif self._is_head_gizmo():
            if self.side.get()=='Template':self.side.set('Wrapped')
        else:
            if self.tool.get()=='Align Donor' and self.gizmo_target.get()=='target_psr':
                self.side.set('Overlay')
        self._update_psr_readout()
        self.schedule()

    def _gizmo_numeric(self):
        t_key=self.gizmo_target.get()
        if self._is_eye_gizmo(t_key):
            self.book.select(2)
            self._sync_eye_sliders()
        elif self._is_head_gizmo(t_key):
            self.book.select(0)
            self._sync_final_xf_ui()
            self.tabs[0].canvas.yview_moveto(1.0)
        else:
            self.transform(t_key)

    def open_head_gizmo(self, mode='move'):
        self.gizmo_target.set('head_xform')
        self.gizmo_mode.set(mode)
        self._sync_gizmo_buttons()
        self.choose_tool('Align Donor')
        if self.side.get()=='Template':self.side.set('Wrapped')
        if self.display.get() in ('Geometry mask','Texture mask'):self.display.set('Lit')
        self._update_psr_readout()
        self.note('Transform Head + Eyes   •   G: Move   •   R: Rotate   •   S: Scale (Shift=uniform)   •   B: back to Sculpt')
        self.schedule()

    def open_eye_gizmo(self):
        self.eyes_visible.set(True)
        side=self.eye_slider_side.get()
        self.gizmo_target.set('eyes_both' if side=='both' else f'eye_{side}')
        self.gizmo_mode.set('move')
        self._sync_gizmo_buttons()
        self.choose_tool('Align Donor')
        self.side.set('Wrapped')
        if self.display.get() not in ('Lit','Base color','Clay'):self.display.set('Lit')
        self._update_psr_readout()
        self.note('Move Eyes 3D Gizmo   •   Drag RGB arrows or gold center handle   •   S: Scale eyes')
        self.schedule()

    def _sync_eye_sliders(self):
        if not hasattr(self,'eye_x_var'):return
        self._syncing_eye_ui=True
        try:
            off=self._eye_offset_cfg()
            side=self.eye_slider_side.get()
            L,R=off['L'],off['R']
            if side=='both':
                self.eye_x_var.set((L[0]-R[0])*500.0)
                self.eye_y_var.set((L[1]+R[1])*500.0)
                self.eye_z_var.set((L[2]+R[2])*500.0)
            else:
                v=L if side=='L' else R
                self.eye_x_var.set(v[0]*1000.0)
                self.eye_y_var.set(v[1]*1000.0)
                self.eye_z_var.set(v[2]*1000.0)
            self.eye_s_var.set(float(off.get('scale',1.0)))
            if hasattr(self,'eye_autofit'):
                self.eye_autofit.set(bool(off.get('auto_fit',True)))
            ec=self._eye_color_cfg()
            self.eye_bright_var.set(float(ec.get('brightness',1.0)))
            self.eye_sat_var.set(float(ec.get('saturation',1.0)))
            rgb=ec.get('iris_rgb',[68,132,204])
            if self.eye_color_swatch is not None:
                self.eye_color_swatch.configure(bg=f'#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}')
            self._sync_eye_preset_buttons()
        finally:
            self._syncing_eye_ui=False

    def _sync_eye_preset_buttons(self):
        ec=self._eye_color_cfg()
        enabled=ec.get('enabled',False)
        cur=tuple(int(c) for c in ec.get('iris_rgb',[68,132,204]))
        for pname,prgb in EYE_PRESETS:
            active=(not enabled and prgb is None) or (enabled and prgb is not None and cur==prgb)
            self.eye_preset_buttons[pname].configure(style='Active.TButton' if active else 'Small.TButton')

    def _on_eye_slider_press(self, _e=None):
        self.eye_slider_dragging=True
        self.eye_slider_saved=self.state()

    def _on_eye_slider_move(self, _val=None, axis=None):
        if self._syncing_eye_ui:return
        off=self._eye_offset_cfg()
        side=self.eye_slider_side.get()
        L=list(off['L']);R=list(off['R'])
        if axis in (None,'x'):
            x=self.eye_x_var.get()/1000.0
            if side=='both':
                # Preserve shared X translation set by the 3D gizmo; adjust spacing around it!
                cx=0.5*(L[0]+R[0])
                L[0]=cx+x;R[0]=cx-x
            elif side=='L':L[0]=x
            else:R[0]=x
        if axis in (None,'y'):
            y=self.eye_y_var.get()/1000.0
            if side=='both':
                dy=0.5*(L[1]-R[1])
                L[1]=y+dy;R[1]=y-dy
            elif side=='L':L[1]=y
            else:R[1]=y
        if axis in (None,'z'):
            z=self.eye_z_var.get()/1000.0
            if side=='both':
                dz=0.5*(L[2]-R[2])
                L[2]=z+dz;R[2]=z-dz
            elif side=='L':L[2]=z
            else:R[2]=z
        off['L']=L;off['R']=R
        if axis in (None,'s'):
            off['scale']=float(np.clip(self.eye_s_var.get(),0.75,1.35))
        self.eyes_visible.set(True)
        self.update_eyes()
        self._update_psr_readout()
        self.schedule()

    def _on_eye_slider_release(self, _e=None):
        if self.eye_slider_dragging and self.eye_slider_saved is not None:
            self.eye_slider_dragging=False
            self.undo=(self.undo+[self.eye_slider_saved])[-32:];self.redo.clear()
            self.eye_slider_saved=None;self.dirty=True;self.title();self.defer_recovery()

    def fit_eye_gap_to_eyes(self):
        self.checkpoint()
        sc=float(self._eye_offset_cfg().get('scale',1.0))
        count=self.project.fit_eye_gap(eye_centers=self.eye_world_centers,eye_scale=sc)
        self.update_eyes();self.cache=None
        self.schedule();self.schedule_material(200)
        self.note(f'Restored Jason eye-socket gap around current eyeballs ({count} verts • Ctrl+Z to undo).')

    def reset_eyes(self):
        self.checkpoint()
        af=bool(self._eye_offset_cfg().get('auto_fit',True))
        self.project.cfg['eye_offset']={'L':[0.0,0.0,0.0],'R':[0.0,0.0,0.0],'scale':1.0,'auto_fit':af}
        self._sync_eye_sliders();self.update_eyes();self._update_psr_readout();self.schedule()
        self.note('Reset eye position and size to default.')

    def set_eye_preset(self, rgb):
        self.checkpoint()
        ec=self._eye_color_cfg()
        if rgb is None:
            ec['enabled']=False
        else:
            ec['enabled']=True;ec['iris_rgb']=[int(c) for c in rgb]
        self.eyes_visible.set(True)
        self._sync_eye_sliders();self.update_eye_texture();self.schedule()
        self.note('Updated eye color.')

    def pick_eye_color(self):
        ec=self._eye_color_cfg()
        rgb=ec.get('iris_rgb',[68,132,204])
        init=f'#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}'
        picked=colorchooser.askcolor(color=init,title='Choose Iris Color',parent=self.root)
        if not picked or picked[0] is None:return
        self.checkpoint()
        ec['enabled']=True;ec['iris_rgb']=[int(round(c)) for c in picked[0]]
        self.eyes_visible.set(True)
        self._sync_eye_sliders();self.update_eye_texture();self.schedule()
        self.note(f"Eye iris color set to {picked[1]}.")

    def _on_eye_color_slide(self, _val=None):
        if self._syncing_eye_ui:return
        ec=self._eye_color_cfg()
        ec['enabled']=True
        ec['brightness']=float(self.eye_bright_var.get())
        ec['saturation']=float(self.eye_sat_var.get())
        self.eyes_visible.set(True)
        self._sync_eye_preset_buttons()
        self.update_eye_texture();self.schedule()

    def _on_eye_color_release(self, _e=None):
        self._on_eye_slider_release()

    def update_eye_texture(self):
        if self.eye_base_rgba is None or not hasattr(self,'eye'):return
        ec=self.project.cfg.get('eye_color')
        rgba=recolor_eye_texture(self.eye_base_rgba,ec,self.project.character)
        rgb=np.ascontiguousarray(rgba[:,:,:3],np.uint8)
        self.eye.color=rgb
        self.eye.color_preview=rgb

    def _active_tex_layer(self):
        layers=self.project.cfg.get('layers',[])
        if not layers:return None,None
        ix=self.layer_index()
        if ix is None or not (0<=ix<len(layers)):
            ix=len(layers)-1
        return ix,layers[ix]

    def _current_tex_mask_array(self):
        if self._stroke_mask is not None:
            return self._stroke_mask
        _,layer=self._active_tex_layer()
        return self.project.get_layer_mask(layer)

    def _sync_tex_layer_combo(self):
        if not hasattr(self,'tex_layer_box'):return
        layers=self.project.cfg.get('layers',[])
        # Top layer first (matching Material tab list order)
        vals=[f"{len(layers)-pos}: {l['name']}" for pos,l in enumerate(reversed(layers))]
        self.tex_layer_box['values']=vals
        ix,_=self._active_tex_layer()
        if ix is not None and vals:
            list_pos=len(layers)-1-ix
            if 0<=list_pos<len(vals):
                self.tex_layer_var.set(vals[list_pos])
        else:
            self.tex_layer_var.set('')

    def _on_layer_list_select(self, _e=None):
        self._sync_tex_layer_combo()
        self._sync_final_xf_ui()
        self._sync_teeth_ui()
        if self.display.get()=='Texture mask' or self.tool.get()=='Texture brush':
            self.schedule()

    def _on_tex_layer_combo(self):
        vals=list(self.tex_layer_box['values'])
        cur=self.tex_layer_var.get()
        if cur in vals:
            list_pos=vals.index(cur)
            self.list.selection_clear(0,'end')
            self.list.selection_set(list_pos)
            self.list.see(list_pos)
            _,layer=self._active_tex_layer()
            if layer:self.note(f"Masking layer: {layer['name']}   •   V: toggle Mask/Lit view")
            self.schedule()

    def paint_selected_layer_mask(self):
        if not self.project.cfg.get('layers'):
            self.note('Add a layer first before painting a layer mask.');return
        self.choose_tool('Texture brush')
        _,layer=self._active_tex_layer()
        if layer:
            self.note(f"Painting mask on layer: {layer['name']}   •   Shift: smooth   •   Ctrl: invert   •   V: Lit/Mask")

    def _fill_active_mask(self, val):
        t=self.tool.get()
        if t not in ('Geometry brush','Texture brush'):return
        self.checkpoint()
        if t=='Geometry brush':
            mask=self.project.mask
            if val<0:mask[:]=1.0-mask
            else:mask[:]=float(val)
            self.project.apply_mask();self.update_eyes();self.cache=None
            self.schedule();self.schedule_material(250)
            target_lbl='geometry mask'
        else:
            _,layer=self._active_tex_layer()
            arr=self.project.get_layer_mask(layer).copy()
            if val<0:arr[:]=1.0-arr
            else:arr[:]=float(val)
            self.project.set_layer_mask(layer,arr)
            self.refresh_controls()
            self.refresh_material()
            target_lbl=f"{layer['name']} mask" if layer else 'texture mask'
        lbl='Inverted' if val<0 else f'Filled to {val:.0%}'
        self.note(f'{lbl} {target_lbl}.')

    def _toggle_mask_preview(self):
        t=self.tool.get()
        mask_disp='Geometry mask' if t=='Geometry brush' else 'Texture mask'
        self.display.set('Lit' if self.display.get()==mask_disp else mask_disp)
        self.draw()

    def _live_tex_blend(self):
        self._live_tex_timer=None
        if self.cache is None:return
        try:
            live=(self._stroke_layer_idx,self._stroke_mask) if self._stroke_mask is not None else None
            col,norm=compose(self.project,self.cache,live_layer_mask=live)
            self.color,self.normal=col,norm
            self.schedule()
        except Exception:
            pass

    def _update_psr_readout(self):
        key=self.gizmo_target.get()
        if self._is_eye_gizmo(key):
            off=self._eye_offset_cfg()
            L=[v*1000 for v in off['L']];R=[v*1000 for v in off['R']]
            sc=float(off.get('scale',1.0))
            self.psr_readout.set(
                f"L Eye (mm): {L[0]:+.1f}, {L[1]:+.1f}, {L[2]:+.1f}\n"
                f"R Eye (mm): {R[0]:+.1f}, {R[1]:+.1f}, {R[2]:+.1f}\n"
                f"Eye Scale : {sc:.0%}"
            )
            return
        if self._is_head_gizmo(key):
            pos,rot,sc=self.project.final_head_xform()
            self.psr_readout.set(
                f"Head Pos (mm): {pos[0]*1000:+.1f}, {pos[1]*1000:+.1f}, {pos[2]*1000:+.1f}\n"
                f"Head Rot (°) : {rot[0]:+.1f}, {rot[1]:+.1f}, {rot[2]:+.1f}\n"
                f"Head Scale   : {sc[0]:.3f}, {sc[1]:.3f}, {sc[2]:.3f}"
            )
            return
        spec=self.project.cfg[key]
        pos=[v*1000 for v in spec['position']]
        rot=spec['rotation'];scl=spec['scale']
        self.psr_readout.set(
            f"Pos (mm): {pos[0]:+.1f}, {pos[1]:+.1f}, {pos[2]:+.1f}\n"
            f"Rot (°) : {rot[0]:+.1f}, {rot[1]:+.1f}, {rot[2]:+.1f}\n"
            f"Scale   : {scl[0]:.3f}, {scl[1]:.3f}, {scl[2]:.3f}"
        )

    def run_topo_conform(self):
        self.checkpoint()
        count=self.project.topo_conform(
            strength=self.conform_strength.get(),
            smoothness=self.conform_smooth.get(),
            max_dist=self.conform_dist.get()/1000.0,
            iterations=8,
            protect_eyes_lips=self.conform_protect.get(),
            respect_mask=self.conform_use_mask.get(),
        )
        self.update_eyes();self.cache=None
        self.schedule();self.schedule_material(200)
        self.note(f'Conformed {count} vertices to Donor topology (landmarks pinned • Ctrl+Z to undo).')

    def run_fix_spikes(self):
        self.checkpoint()
        count=self.project.fix_spikes(threshold_mm=1.6,stretch_limit=1.95,iterations=4)
        if count==0:
            self.undo.pop()
            self.note('No irregular vertex spikes found (mesh is clean).')
            return
        self.update_eyes();self.cache=None
        self.schedule();self.schedule_material(200)
        self.note(f'Cleaned {count} spiky / irregular vertices (Ctrl+Z to undo).')

    def reset_sculpt(self):
        if not self.project.sculpt.any():
            self.note('No sculpt or conform offsets to reset.');return
        self.checkpoint()
        self.project.sculpt[:]=0.0
        self.project.apply_mask();self.update_eyes();self.cache=None
        self.schedule();self.schedule_material(200)
        self.note('Reset sculpt and topo-conform offsets.')

    def autofit_donor(self):
        p=self.project
        s=p.source;t=p.target.p
        scale=float(np.ptp(s[:,1])/max(np.ptp(t[:,1]),1e-6))
        c_s=(s.min(0)+s.max(0))*0.5;c_t=(t.min(0)+t.max(0))*0.5
        shift=c_s-c_t*scale
        self.checkpoint()
        p.cfg['target_psr']=dict(position=shift.tolist(),rotation=[0.,0.,0.],scale=[scale,scale,scale])
        self._update_psr_readout();self.recalc()
        self.note('Auto-fitted Donor bounding box to Jason.')

    def note(self,text):self.status.set(text)

    def shortcuts(self):
        actions={
            'f':self.front,'1':lambda:self.preset(0),'2':lambda:self.preset(35),
            '3':lambda:self.preset(90),'4':lambda:self.preset(-90),'5':lambda:self.preset(180),
            'o':self.toggle_overlay,'v':self.cycle_display,'z':self.toggle_xray,
            'x':lambda:(self.symmetric.set(not self.symmetric.get()),self.schedule()),
            'g':lambda:self.set_gizmo_mode('move'),
            'r':lambda:self.set_gizmo_mode('rotate'),
            's':lambda:self.set_gizmo_mode('scale'),
            'n':lambda:self.choose_tool('Face Nodes'),
            'b':lambda:self.choose_tool('Sculpt brush'),
            'm':lambda:self.choose_tool('Geometry brush'),
            't':lambda:self.choose_tool('Texture brush'),
            'l':lambda:self.choose_tool('Pair landmarks'),
            'i':lambda:self.choose_tool('Inspect'),
            'bracketleft':lambda:self.bump_radius(-4),
            'bracketright':lambda:self.bump_radius(4),
            'braceleft':lambda:self.flow.set(max(.01,round(self.flow.get()-.05,2))),
            'braceright':lambda:self.flow.set(min(1.,round(self.flow.get()+.05,2))),
            'Delete':lambda:self.remove_point() if self.book.index('current')==0 and self.tool.get()=='Pair landmarks' else None,
            'BackSpace':lambda:self.remove_point() if self.book.index('current')==0 and self.tool.get()=='Pair landmarks' else None,
            'Escape':self.cancel_action,'F1':self.help
        }
        def key(e):
            if isinstance(e.widget,(ttk.Entry,tk.Entry,ttk.Spinbox)) or e.state & 0xC:return
            k=e.keysym
            fn=actions.get(k) or actions.get(k.lower())
            if fn:fn();return 'break'
            if k=='Tab':self.focus_view();return 'break'
        self.root.bind('<KeyPress>',key,add='+')
        self.root.bind('<Control-o>',lambda _:self.open())
        self.root.bind('<Control-Shift-S>',lambda _:self.save_as())
        for cv in self.views:cv.configure(takefocus=True)

    def bump_radius(self,delta):
        self.radius.set(float(np.clip(self.radius.get()+delta,4,120)))
        self._on_radius_change()

    def toggle_overlay(self):
        self.side.set('Wrapped' if self.side.get()=='Overlay' else 'Overlay');self.draw()

    def toggle_xray(self):
        self.xray.set(not self.xray.get())
        self._on_xray_toggle()

    def _on_xray_toggle(self):
        on=self.xray.get()
        if on:
            rm=self.xray_depth.get()
            reach_s='Full through-mesh' if rm>=119.5 else f'{rm:.0f} mm depth reach'
            self.note(f'X-Ray Topo ON ({reach_s})   •   Amber wireframe = hidden geometry reachable by brushes')
        else:
            self.note('X-Ray Topo OFF   •   Brushes operate on visible front surface only.')
        if self.brush_cursor and self.tool.get().endswith('brush'):
            self.paint_ring(*self.brush_cursor)
        self.schedule()

    def cycle_display(self):
        order=['Lit','Clay','Base color']
        cur=self.display.get()
        self.display.set(order[(order.index(cur)+1)%len(order)] if cur in order else 'Lit')
        self.draw()

    def help(self):
        win=tk.Toplevel(self.root);win.title('Jasonifier controls');win.transient(self.root)
        win.configure(background=ui.PANEL)
        bindings=[
            ('Orbit both views','Left-drag (Inspect), Right-drag, or Alt + Left-drag'),
            ('Pan both views','Middle-drag or Shift + Right-drag'),
            ('Zoom around pointer','Mouse wheel or Ctrl + Right-drag'),
            ('Frame / reset camera','F or Double-click Middle button'),
            ('Camera presets','1 Front • 2 3/4 • 3 Left • 4 Right • 5 Back'),
            ('Focus one viewport','Tab or Focus button'),
            ('Overlay / Cycle display','O / V'),
            ('X-Ray topo & sculpt-through','Z  (see & brush hidden internal geometry)'),
            ('3D Transform Gizmos','G Move • R Rotate • S Scale (Shift = snap/uniform)'),
            ('Tools','I Inspect • N Face Nodes • G Align • L Landmarks • B Sculpt • M Geo • T Tex'),
            ('Face Nodes (Sims)','Drag pins • Shift=Size/Puff • Ctrl=Canthal Tilt/Angle • Right-click=Reset'),
            ('Landmarks','Drag any pin on Jason/Donor • Hover syncs pairs • Del removes'),
            ('Mix Coords brushes','Conform (→ Donor) & To Base (→ Jason) in Sculpt/Mix'),
            ('Brush radius','[ / ] or Ctrl + Mouse wheel'),
            ('Brush strength','Shift + [ / ] or Shift + Mouse wheel'),
            ('Mirror brush','X'),
            ('Smooth / Invert while brushing','Hold Shift / Hold Ctrl'),
            ('Cancel / Inspect','Esc'),
            ('Save / Save as','Ctrl+S / Ctrl+Shift+S'),
            ('Undo / Redo','Ctrl+Z / Ctrl+Y'),
        ]
        for r,(action,binding) in enumerate(bindings):
            ttk.Label(win,text=action,padding=(12,4)).grid(row=r,column=0,sticky='w')
            ttk.Label(win,text=binding,padding=(12,4),foreground=ui.ACCENT).grid(row=r,column=1,sticky='w')

    def _cleanup_tool_state(self):
        self.release()
        self.pending=None
        self.mark_hover=None;self.mark_drag=None
        self.node_hover=None;self.node_drag=None;self.node_readout=None
        self.gizmo_hover=[None,None];self.gizmo_drag=None;self.gizmo_readout=None
        self.donor_proxy_pts=None;self.brush_cursor=None
        self.inspect_drag=None;self.orbit_at=None;self.cam_mode=None
        for cv in self.views:
            cv.delete('brush');cv.delete('gizmo');cv.delete('nodes')

    def choose_tool(self,tool):
        self.book.select(0);self.tool.set(tool);self.change_tool()

    def cancel_action(self):
        if self.tool.get()=='Pair landmarks' and self.pending is not None:
            self.pending=None
            self.note('Cancelled placement   •   Click Jason to add a custom landmark, or drag any pin.')
            self.schedule();return
        self._cleanup_tool_state()
        self.tool.set('Inspect');self._sync_tool_buttons()
        if self.side.get() in ('Overlay','Template'):self.side.set('Wrapped')
        if self.display.get() in ('Geometry mask','Texture mask'):self.display.set('Lit')
        self.tool_context();self._update_cursors()
        self.note('Inspect • Left-drag to orbit, click Jason for skin weights.');self.schedule()

    def tool_context(self):
        for frame in [self.brush_panel,self.point_panel,self.align_panel,self.inspect_panel,self.nodes_panel]:frame.pack_forget()
        t=self.tool.get()
        frame=(self.brush_panel if t.endswith('brush') else
               self.nodes_panel if t=='Face Nodes' else
               self.point_panel if t=='Pair landmarks' else
               self.align_panel if t=='Align Donor' else self.inspect_panel)
        frame.pack(fill='x')
        if t=='Face Nodes':
            self._sync_node_ui()
        if hasattr(self,'tabs'):
            self.tabs[0].refresh(reset_scroll=True)
            self.root.after_idle(lambda:self.tabs[0].refresh(reset_scroll=True))

    def _update_cursors(self):
        t=self.tool.get()
        if t=='Pair landmarks':
            for cv in self.views:cv.configure(cursor='crosshair')
        elif t.endswith('brush'):
            self.views[0].configure(cursor='crosshair')
            self.views[1].configure(cursor='')
        else:
            for cv in self.views:cv.configure(cursor='')

    def step_point(self,step):
        names=list(self.landbox['values'])
        if names:
            current=names.index(self.landmark.get()) if self.landmark.get() in names else 0
            self.landmark.set(names[(current+step)%len(names)]);self.pick_existing()

    def load_state(self):
        p=self.project
        self._cleanup_tool_state()
        self.generation+=1;self.wanted=False;self.deferred=None
        if self.material_timer:self.root.after_cancel(self.material_timer);self.material_timer=None
        self.proxy=ui.proxy(p.target);self.proxy_tree=cKDTree(self.proxy.p)
        self.left_cache=None;self.left_photo_key=None
        self.right_cache=None;self.right_photo_key=None
        self._bump_geom()
        self.source_bounds=(p.source.min(0),p.source.max(0))
        self.rig_transform_cache={}
        self.cache=None;self.color=self.normal=None
        self.eye_glb=GLB(p.resolve('eyes'));self.eye=Surface(self.eye_glb)
        _,self.eye_base_rgba=load_eye_rgba(self.eye_glb)
        world,_=skeleton(self.eye_glb)
        self.centers={s:next(world[i][:3,3] for i,n in enumerate(self.eye_glb.doc['nodes']) if n.get('name')==f'FB_{s}_Eyeball_Roll') for s in ['L','R']}
        teeth_path=ROOT/('base/lucia/Lucia_Teeth_LOD0.glb' if p.character=='lucia' else 'base/teeth/Jason_Teeth_LOD0.glb')
        self.teeth=Surface(GLB(teeth_path)) if teeth_path.is_file() else None
        self.teeth_fit=self.teeth.p.copy() if self.teeth is not None else None
        self.tree=cKDTree(p.base.p);self.update_eyes();self.update_eye_texture();self._sync_eye_sliders();self._sync_teeth_ui();self.refresh_controls()
        self.strength_var.set(float(p.cfg.get('strength',1.0)))
        self.strength_lbl.set(f"{self.strength_var.get():.0%}")
        self.poses=['Neutral']+p.base_glb.doc['meshes'][0]['extras']['targetNames']
        self.posebox['values']=self.poses;self.pose.set('Neutral')
        self.pending=None;self.undo=[];self.redo=[];self.dirty=False
        recent=[str(p.path)]+[x for x in self.settings.get('recent',[]) if x!=str(p.path)]
        self.settings['recent']=recent[:8];self.recent_menu.delete(0,'end')
        for x in recent[:8]:
            self.recent_menu.add_command(label=x,command=lambda x=x:self.open_path(x))
        view=self.settings.get('views',{}).get(str(p.path),{})
        self.angles=list(view.get('angles',[0.,0.]));self.zoom=view.get('zoom',1.)
        self.pan=np.array(view.get('pan',[0.,0.]),dtype=float)
        self.radius.set(view.get('radius',38));self.flow.set(view.get('flow',.3));self.symmetric.set(view.get('mirror',False))
        self._update_cursors();self.title();self.schedule();self.refresh_material()
        self.note('Left-drag / Right-drag: Orbit   •   Middle-drag / Shift+Right: Pan   •   Wheel: Zoom   •   F1: Controls')

    def title(self):
        app_name='Luciafier' if self.project.character=='lucia' else 'Jasonifier'
        self.root.title(f"{'*' if self.dirty else ''}{self.project.path.stem} ({self.project.character_label}) — {app_name}")

    def _sync_final_xf_ui(self):
        if not hasattr(self,'fx_vars'): return
        pos,rot,sc=self.project.final_head_xform()
        vals={'px':pos[0]*1000.0,'py':pos[1]*1000.0,'pz':pos[2]*1000.0,
              'rx':rot[0],'ry':rot[1],'rz':rot[2],
              'sx':sc[0],'sy':sc[1],'sz':sc[2]}
        self._fx_syncing=True
        try:
            for k,(var,unit) in self.fx_vars.items():
                v=vals[k]
                var.set(v)
                if unit=='mm': self.fx_lbls[k].set(f'{v:+.1f} mm')
                elif unit=='°': self.fx_lbls[k].set(f'{v:+.1f}°')
                else: self.fx_lbls[k].set(f'{v:.3f}x')
        finally:
            self._fx_syncing=False

    def _on_final_xf_press(self,event=None):
        self._fx_undo_state=self.state()

    def _on_final_xf_slide(self,key=None):
        if getattr(self,'_fx_syncing',False): return
        px=self.fx_vars['px'][0].get(); py=self.fx_vars['py'][0].get(); pz=self.fx_vars['pz'][0].get()
        rx=self.fx_vars['rx'][0].get(); ry=self.fx_vars['ry'][0].get(); rz=self.fx_vars['rz'][0].get()
        if key in ('sx','sy','sz') and self.fx_uniform.get():
            sv=self.fx_vars[key][0].get()
            sx=sy=sz=sv
        else:
            sx=self.fx_vars['sx'][0].get(); sy=self.fx_vars['sy'][0].get(); sz=self.fx_vars['sz'][0].get()
        self.project.cfg['final_head_xform']={
            'position':[px/1000.0,py/1000.0,pz/1000.0],
            'rotation':[rx,ry,rz],
            'scale':[sx,sy,sz],
        }
        self._sync_final_xf_ui()
        self.project.apply_mask_fast()
        self.update_eyes()
        self._update_psr_readout()
        self.dirty=True
        self.title()
        self.schedule()

    def _on_final_xf_release(self,event=None):
        if self._fx_undo_state is not None:
            self.undo=(self.undo+[self._fx_undo_state])[-32:];self.redo.clear()
            self._fx_undo_state=None
            self.project.apply_mask();self.update_eyes()
            self.dirty=True;self.title();self.defer_recovery();self.schedule()

    def _reset_final_xf(self):
        self.checkpoint()
        self.project.cfg['final_head_xform']={'position':[0.0,0.0,0.0],'rotation':[0.0,0.0,0.0],'scale':[1.0,1.0,1.0]}
        self._sync_final_xf_ui()
        self.project.apply_mask()
        self.update_eyes()
        self._update_psr_readout()
        self.schedule()
        self.note('Reset Head + Eyes transform (sculpt & wrap preserved).')

    def update_eyes(self):
        p=self.project
        eye_shifts_pre,_,eye_scales=p.compute_eye_transform(self.centers,base_tree=self.tree)
        self.eye_fit,self.eye_world_centers=p.transform_eye_points(self.eye.p,self.centers,eye_shifts_pre,eye_scales)
        self.update_teeth()

    def _teeth_offset_cfg(self):
        cfg=self.project.cfg.setdefault('teeth_offset',{})
        cfg.setdefault('position',[0.0,0.0,0.0])
        cfg.setdefault('scale',1.0)
        cfg.setdefault('auto_fit',True)
        return cfg

    def update_teeth(self):
        if getattr(self,'teeth',None) is None:return
        self.teeth_fit=self.project.transform_teeth_points(self.teeth.p,base_tree=self.tree)

    def _sync_teeth_ui(self):
        if not hasattr(self,'teeth_vars'):return
        cfg=self.project.cfg.get('teeth_offset') or {}
        pos=cfg.get('position',[0.0,0.0,0.0])
        sc=float(cfg.get('scale',1.0))
        vals={'px':float(pos[0])*1000.0,'py':float(pos[1])*1000.0,'pz':float(pos[2])*1000.0,'sc':sc}
        self._teeth_syncing=True
        try:
            if hasattr(self,'teeth_autofit'):
                self.teeth_autofit.set(bool(cfg.get('auto_fit',True)))
            for k,(var,unit) in self.teeth_vars.items():
                v=vals[k];var.set(v)
                self.teeth_lbls[k].set(f'{v:+.1f} mm' if unit=='mm' else f'{v:.3f}x')
        finally:
            self._teeth_syncing=False

    def _on_teeth_autofit_toggle(self):
        self.checkpoint()
        on=bool(self.teeth_autofit.get())
        self._teeth_offset_cfg()['auto_fit']=on
        self.update_teeth();self.schedule()
        self.note('Auto-fit teeth ON (follows mouth warp).' if on else 'Auto-fit teeth OFF (manual sliders only).')

    def _on_teeth_press(self,_e=None):
        self._teeth_undo_state=self.state()

    def _on_teeth_slide(self,_key=None):
        if getattr(self,'_teeth_syncing',False):return
        cfg=self._teeth_offset_cfg()
        px=self.teeth_vars['px'][0].get();py=self.teeth_vars['py'][0].get();pz=self.teeth_vars['pz'][0].get()
        sc=self.teeth_vars['sc'][0].get()
        cfg['position']=[px/1000.0,py/1000.0,pz/1000.0]
        cfg['scale']=float(sc)
        self._sync_teeth_ui()
        self.teeth_visible.set(True)
        self.update_teeth();self.dirty=True;self.title();self.schedule()

    def _on_teeth_release(self,_e=None):
        if self._teeth_undo_state is not None:
            self.undo=(self.undo+[self._teeth_undo_state])[-32:];self.redo.clear()
            self._teeth_undo_state=None;self.dirty=True;self.title();self.defer_recovery()

    def _reset_teeth(self):
        self.checkpoint()
        af=bool(self._teeth_offset_cfg().get('auto_fit',True))
        self.project.cfg['teeth_offset']={'position':[0.0,0.0,0.0],'scale':1.0,'auto_fit':af}
        self._sync_teeth_ui();self.update_teeth();self.schedule()
        self.note('Reset teeth position and scale to default.')

    def refresh_controls(self):
        names=[l['name'] for l in self.project.cfg['landmarks']]
        if hasattr(self,'mark_header'):
            self.mark_header.set(f'Landmarks ({len(names)}) — click to add, drag pins')
        self.landbox['values']=names
        if self.landmark.get() not in names:self.landmark.set(names[0] if names else '')
        self.mark_list.delete(0,'end')
        for idx,n in enumerate(names,start=1):
            self.mark_list.insert('end',f'{idx:02d}  {n}')
        if self.landmark.get() in names:
            sel=names.index(self.landmark.get())
            self.mark_list.selection_set(sel);self.mark_list.see(sel)
        prev_sel=self.list.curselection()
        prev_pos=prev_sel[0] if prev_sel else 0
        self.list.delete(0,'end')
        for l in reversed(self.project.cfg['layers']):
            mb='  [M]' if self.project.has_layer_mask(l) else ''
            self.list.insert('end',f"{'●' if l.get('enabled',True) else '○'}  {l['name']}  {l['opacity']:.0%}{mb}")
        if self.list.size():
            self.list.selection_set(min(prev_pos,self.list.size()-1))
        self._sync_tex_layer_combo()
        self._sync_final_xf_ui()
        self._sync_teeth_ui()
        self._on_node_filter_change()

    def _bump_geom(self):
        self._geom_ver+=1
        self.left_cache=None;self.left_photo_key=None

    def _visible_face_nodes(self):
        grp=NODE_FILTER_GROUPS.get(self.node_filter.get())
        metas=getattr(self.project,'face_nodes_meta',[])
        return [m for m in metas if grp is None or m['group'] in grp]

    def _on_node_filter_change(self):
        vis=self._visible_face_nodes()
        names=[m['name'] for m in vis]
        if hasattr(self,'node_combo'):
            self.node_combo['values']=names
            if self.node_selected.get() not in names and names:
                self.node_selected.set(names[0])
        self._sync_node_ui()
        self._redraw_face_nodes_only()

    def _sync_node_ui(self):
        if not hasattr(self,'node_vars') or not hasattr(self.project,'face_nodes_meta'): return
        self._syncing_node_ui=True
        try:
            name=self.node_selected.get()
            d=self.project.get_face_node(name)
            mv=d['move']
            # Show X as outward (+ = away from midline) for R nodes so sliders feel symmetric
            sign=-1.0 if name.startswith('R ') else 1.0
            self.node_vars['x'].set(mv[0]*1000.0*sign)
            self.node_vars['y'].set(mv[1]*1000.0)
            self.node_vars['z'].set(mv[2]*1000.0)
            self.node_vars['tilt'].set(d['tilt'])
            self.node_vars['scale'].set(d['scale'])
            self.node_vars['radius'].set(d['radius'])
            self.node_lbls['x'].set(f'{mv[0]*1000.0*sign:+.1f} mm')
            self.node_lbls['y'].set(f'{mv[1]*1000.0:+.1f} mm')
            self.node_lbls['z'].set(f'{mv[2]*1000.0:+.1f} mm')
            self.node_lbls['tilt'].set(f'{d["tilt"]:+.1f}°')
            self.node_lbls['scale'].set(f'{d["scale"]:+.0%}')
            self.node_lbls['radius'].set(f'{d["radius"]:.0%}')
            cnt=len(self.project.cfg.get('face_nodes') or {})
            self.node_active_lbl.set(f'{cnt} node{"s" if cnt!=1 else ""} adjusted')
        finally:
            self._syncing_node_ui=False

    def _on_node_slider_press(self, _e=None):
        self.node_slider_dragging=True
        self.node_slider_saved=self.state()

    def _on_node_slider_slide(self, key, val):
        if self._syncing_node_ui: return
        name=self.node_selected.get()
        if not name: return
        v=float(val)
        cur=self.project.get_face_node(name)
        mv=list(cur['move']); sc=cur['scale']; tl=cur['tilt']; rad=cur['radius']
        sign=-1.0 if name.startswith('R ') else 1.0
        if key=='x': mv[0]=(v/1000.0)*sign; self.node_lbls['x'].set(f'{v:+.1f} mm')
        elif key=='y': mv[1]=v/1000.0; self.node_lbls['y'].set(f'{v:+.1f} mm')
        elif key=='z': mv[2]=v/1000.0; self.node_lbls['z'].set(f'{v:+.1f} mm')
        elif key=='tilt': tl=v; self.node_lbls['tilt'].set(f'{v:+.1f}°')
        elif key=='scale': sc=v; self.node_lbls['scale'].set(f'{v:+.0%}')
        elif key=='radius': rad=v; self.node_lbls['radius'].set(f'{v:.0%}')
        self.project.set_face_node(name,move=mv,scale=sc,tilt=tl,radius=rad,mirror=self.node_mirror.get())
        self.project.apply_mask_fast();self._bump_geom()
        self.update_eyes()
        cnt=len(self.project.cfg.get('face_nodes') or {})
        self.node_active_lbl.set(f'{cnt} node{"s" if cnt!=1 else ""} adjusted')
        self.schedule()

    def _on_node_slider_release(self, _e=None):
        if self.node_slider_dragging and self.node_slider_saved is not None:
            self.node_slider_dragging=False
            self.undo=(self.undo+[self.node_slider_saved])[-32:];self.redo.clear()
            self.node_slider_saved=None;self.dirty=True;self.title();self.defer_recovery()
            self.project.apply_mask();self._bump_geom();self.update_eyes();self.cache=None
            self.schedule();self.schedule_material(260)

    def _reset_selected_node(self, name=None):
        nm=name or self.node_selected.get()
        if not nm: return
        self.checkpoint()
        self.project.reset_face_node(nm,mirror=self.node_mirror.get())
        self.project.apply_mask();self._bump_geom();self.update_eyes();self.cache=None
        self._sync_node_ui();self.schedule();self.schedule_material(220)
        self.note(f'Reset {nm}' + (' (+ mirror)' if self.node_mirror.get() and self.project._face_nodes_meta_map[nm]['mirror'] else '') + '.')

    def _reset_all_nodes(self):
        if not self.project.cfg.get('face_nodes'):
            self.note('No Face Node adjustments to reset.');return
        self.checkpoint()
        self.project.reset_all_face_nodes()
        self.project.apply_mask();self._bump_geom();self.update_eyes();self.cache=None
        self._sync_node_ui();self.schedule();self.schedule_material(220)
        self.note('Reset all Face Nodes.')

    def _bake_nodes(self):
        if not self.project.cfg.get('face_nodes'):
            self.note('No active Face Nodes to bake.');return
        self.checkpoint()
        self.project.bake_face_nodes_to_sculpt()
        self._bump_geom();self.update_eyes();self.cache=None
        self._sync_node_ui();self.schedule();self.schedule_material(220)
        self.note('Baked all Face Node adjustments into Sculpt layer.')

    def _hit_face_node(self, x, y):
        best=None;best_d=14.0
        for name,(nx,ny,vis) in self.node_screen.items():
            d=((x-nx)**2+(y-ny)**2)**0.5
            if d<best_d:
                best_d=d;best=name
        return best

    def _redraw_face_nodes_only(self):
        if self.views:
            self._draw_face_nodes(self.views[0])

    def _draw_face_nodes(self, cv):
        cv.delete('nodes')
        self.node_screen={}
        if self.tool.get()!='Face Nodes' or not self.buffers or self.buffers[0] is None:
            return
        depth=self.depths[0]
        if depth is None: return
        face,bary,q,surf,fx,fy=self.buffers[0]
        h,w=face.shape
        zoom=self.zoom*min(w/.78,h)/min(w,h)
        bounds=self.source_bounds
        p=self.project
        metas=self._visible_face_nodes()
        if not metas: return
        spec=p.cfg['source_psr']
        pts=[]
        for m in metas:
            if m.get('whole_eye') and m['side'] in getattr(self,'eye_world_centers',{}):
                # Place the whole-eye Sims pin right on the front cornea/pupil of the eyeball!
                pts.append(np.asarray(self.eye_world_centers[m['side']],F32)+np.array([0.0,0.0,0.0155],F32))
            else:
                pts.append(p.fit[m['v_idx']])
        pts=np.array(pts,F32)
        world_pts=place(pts,spec)
        pix,_=camera(world_pts,w,h,self.angles,zoom,bounds,self.pan)
        scale_px=min(w,h)*0.90/max(bounds[1]-bounds[0])*zoom/max(fx,1e-6)
        sel=self.node_selected.get()
        hov=self.node_drag['name'] if self.node_drag else self.node_hover
        show_all=self.node_labels.get()
        fn_cfg=p.cfg.get('face_nodes') or {}
        for m,pt in zip(metas,pix):
            name=m['name']
            px_i,py_i=int(round(pt[0])),int(round(pt[1]))
            vis=True
            if 0<=px_i<w and 0<=py_i<h and np.isfinite(depth[py_i,px_i]):
                vis=bool(pt[2]>=depth[py_i,px_i]-0.012)
            x,y=float(pt[0]/fx),float(pt[1]/fy)
            self.node_screen[name]=(x,y,vis)
            col=NODE_GROUP_COLORS.get(m['group'],'#ffd166')
            is_hov=(name==hov)
            is_sel=(name==sel)
            is_mod=(name in fn_cfg)
            is_whole=bool(m.get('whole_eye'))
            if is_hov or is_sel:
                rad_m=m['default_radius']*p.get_face_node(name)['radius']
                r_px=max(10.0,min(180.0,rad_m*scale_px))
                cv.create_oval(x-r_px,y-r_px,x+r_px,y+r_px,outline=col,dash=(4,4),width=1.4 if is_hov else 1.0,tags='nodes')
            r=(8.0 if is_hov else 6.8) if is_whole else (7.0 if is_hov else (6.0 if is_sel else (5.0 if is_mod else 4.2)))
            fill='#ffffff' if (is_whole and (is_hov or is_sel)) else (col if vis else '#49525e')
            outline='#ffffff' if (is_hov or is_sel) else ('#11161c' if vis else '#2b313a')
            ow=2.2 if (is_hov or is_sel) else 1.2
            if is_whole:
                # Distinctive target ring for Whole Eye (moves socket + eyeball + scales eyeball together!)
                cv.create_oval(x-r-2.5,y-r-2.5,x+r+2.5,y+r+2.5,outline=col,width=1.8 if (is_hov or is_sel) else 1.3,tags='nodes')
            cv.create_oval(x-r,y-r,x+r,y+r,fill=fill,outline=outline,width=ow,tags='nodes')
            if is_mod and not (is_hov or is_sel):
                cv.create_oval(x-r-2.5,y-r-2.5,x+r+2.5,y+r+2.5,outline=col,width=1.2,tags='nodes')
            if is_hov or is_sel or (show_all and vis):
                cv.create_text(x+r+5,y-r-2,text=name,anchor='sw',
                               fill='#ffffff' if (is_hov or is_sel) else col,
                               font=('Segoe UI',9 if (is_hov or is_sel) else 8,'bold' if (is_hov or is_sel) else 'normal'),
                               tags='nodes')
        if self.node_readout:
            rx,ry,rtxt=self.node_readout
            cv.create_rectangle(rx+12,ry-28,rx+12+len(rtxt)*6.8+12,ry-6,fill='#14191f',outline=ui.ACCENT,width=1,tags='nodes')
            cv.create_text(rx+18,ry-17,text=rtxt,anchor='w',fill='#ffffff',font=('Segoe UI',9,'bold'),tags='nodes')

    def schedule(self):
        if not self.after_draw:self.after_draw=self.root.after(16,self.draw)

    def _set_canvas_image(self, i, cv, im, width, height):
        if im.shape[1]==width and im.shape[0]==height:
            pil=Image.fromarray(im)
        else:
            fast=bool(self.moving or self.drag or self.node_drag or self.gizmo_drag or self.node_slider_dragging or self.strength_dragging)
            filt=Image.Resampling.NEAREST if fast else Image.Resampling.BILINEAR
            pil=Image.fromarray(im).resize((width,height),filt)
        photo=ImageTk.PhotoImage(pil)
        self.photos[i]=photo
        if self.canvas_imgs[i] is None:
            self.canvas_imgs[i]=cv.create_image(0,0,image=photo,anchor='nw',tags='bg')
            cv.tag_lower('bg')
        else:
            cv.itemconfigure(self.canvas_imgs[i],image=photo)

    def draw(self):
        if self.after_draw:self.root.after_cancel(self.after_draw)
        self.after_draw=None
        if not hasattr(self,'poses') or not self.root.winfo_exists():return
        try:
            self._draw_impl()
        except MemoryError:
            self.left_cache=None;self.left_photo_key=None
            self.right_cache=None;self.right_photo_key=None
            self.rig_transform_cache.clear()
            gc.collect()
            self.note('Low system memory — cleared viewport cache. Close memory-heavy apps and retry.')

    def _draw_impl(self):
        p=self.project
        if self.live_shade and self.drag:
            initial,shading=self.stroke_normals
            p.fit_n=unit(shading+p.surface_normals()-initial).astype(F32);self.live_shade=False
            self._bump_geom()
        bounds=self.source_bounds
        mode={'Lit':'lit','Clay':'clay','Normals':'normal','Base color':'base','Geometry mask':'mask','Texture mask':'mask'}[self.display.get()]
        wrapped=self.side.get()!='Template'
        pos=p.fit if wrapped else p.base.p
        pose_name=self.pose.get(); pose_w=self.poseweight.get()
        smile_on=bool(wrapped and getattr(self,'teeth_smile',None) and self.teeth_smile.get())
        smile_w=self.teeth_smile_w.get() if smile_on else 0.0
        if wrapped and pose_name in self.poses[1:]:
            pos=pos+(p.expression(self.poses.index(pose_name)-1)-pos)*pose_w
        elif smile_on:
            pos=p.smile_pose(smile_w)
        fast_mode=bool(self.moving or self.drag or self.node_drag or self.gizmo_drag or self.node_slider_dragging or self.strength_dragging)
        new_buffers=list(self.buffers) if len(self.buffers)==2 else [None,None]
        for i,cv in enumerate(self.views):
            if self.selected_view is not None and i!=self.selected_view:
                continue
            width,height=max(cv.winfo_width(),40),max(cv.winfo_height(),40)
            # Fast C++ shader keeps face sharp even during motion; Donor uses proxy while moving.
            max_dim=(440 if i else 560) if fast_mode else 960
            factor=min(1.0,max_dim/max(width,height))
            w,h=max(2,int(width*factor)),max(2,int(height*factor))
            zoom=self.zoom*min(w/.78,h)/min(w,h)
            surf=(self.proxy if fast_mode else p.target) if i else p.base
            if i:
                if self.donor_proxy_pts is not None:
                    surf=self.proxy;pts=self.donor_proxy_pts
                else:
                    pts=p.donor[surf.source_indices] if hasattr(surf,'source_indices') else p.donor
                pts=p.donor_transformed(pts)
            else:
                pts=place(pos,p.cfg['source_psr'])
            local_mode=mode if not i or mode!='mask' else 'clay'
            col=None if i or not wrapped else self.color
            if local_mode=='mask':col=(p.mask if self.display.get()=='Geometry mask' else self._current_tex_mask_array())[:,None]
            normal=surf.n if i else (p.fit_n if wrapped else p.base.n)
            spec=p.cfg['target_psr' if i else 'source_psr']
            psr_sig=(tuple(spec['position']),tuple(spec['rotation']),tuple(spec['scale']))
            hx_pos,hx_rot,hx_sc=p.final_head_xform()
            hx_sig=(tuple(hx_pos.tolist()),tuple(hx_rot.tolist()),tuple(hx_sc.tolist()))
            if i:
                cache_key=(id(p.donor),id(surf),w,h,tuple(self.angles),zoom,tuple(self.pan),local_mode,self.light.get(),psr_sig,hx_sig)
            else:
                ov_sig=(self.side.get(),self.overlay_alpha.get() if self.side.get()=='Overlay' else 0.0)
                xr_sig=(self.xray.get(),self.xray_depth.get() if self.xray.get() else 0.0)
                et_sig=(self.eyes_visible.get(),id(self.eye_fit),id(self.eye.color),
                        self.teeth_visible.get(),id(self.teeth_fit))
                cache_key=(self._geom_ver,p._geom_ver,id(p.fit),id(p.fit_n),id(col),id(self.normal),w,h,tuple(self.angles),zoom,tuple(self.pan),
                           local_mode,self.light.get(),psr_sig,hx_sig,ov_sig,xr_sig,et_sig,pose_name,pose_w,smile_on,smile_w)
            reused=False
            if i and self.right_cache and self.right_cache[0]==cache_key:
                im,face,bary,depth,q=self.right_cache[1]
                reused=True
            elif (not i) and self.left_cache and self.left_cache[0]==cache_key:
                im,face,bary,depth,q=self.left_cache[1]
                reused=True
            else:
                transform_key=(id(normal),tuple(spec['scale']),tuple(spec['rotation']),hx_sig if i else None)
                if i and transform_key in self.rig_transform_cache:
                    normal=self.rig_transform_cache[transform_key]
                else:
                    rot_s=Rotation.from_euler('xyz',spec['rotation'],degrees=True).as_matrix().astype(F32)
                    normal=unit((normal/np.asarray(spec['scale'],F32)) @ rot_s.T).astype(F32)
                    if i:
                        normal=p.donor_normals_transformed(normal)
                        if len(self.rig_transform_cache)>=4:self.rig_transform_cache.clear()
                        self.rig_transform_cache[transform_key]=normal
                xray_on=(not i and self.xray.get())
                im,face,bary,depth,q=render(
                    surf,pts,w,h,self.angles,zoom,local_mode,col,normal,bounds,
                    self.light.get(),self.normal if wrapped and not i else None,self.pan,
                    return_extra=True,cull=1 if (i or xray_on) else 0)
                if xray_on:
                    # Translucent X-Ray: layer cool-tinted internal backfaces behind semi-transparent front skin
                    back_im,back_f,_=render(
                        surf,pts,w,h,self.angles,zoom,'clay',None,-normal,bounds,
                        self.light.get(),None,self.pan,cull=-1)
                    base_bg=np.full_like(im,(35,39,45))
                    bm=back_f>=0
                    if bm.any():
                        btint=np.clip(back_im[bm].astype(np.float32)*np.array([0.48,0.68,0.88],F32),0,255)
                        base_bg[bm]=(base_bg[bm].astype(np.float32)*0.55+btint*0.45).astype(np.uint8)
                    fm=face>=0
                    if fm.any():
                        base_bg[fm]=(base_bg[fm].astype(np.float32)*0.48+im[fm].astype(np.float32)*0.52).astype(np.uint8)
                    im=base_bg
                if not i and self.eyes_visible.get() and mode in ('lit','base','clay'):
                    ep=place(self.eye_fit if wrapped else self.eye.p,p.cfg['source_psr'])
                    ei,ef,eb,edepth,_=render(self.eye,ep,w,h,self.angles,zoom,local_mode,bounds=bounds,pan=self.pan,return_extra=True,cull=1)
                    good=ef>=0
                    show=good & ((face<0)|(edepth>depth))
                    im[show]=ei[show]
                    if self.xray.get():
                        occ=good & ~show
                        if occ.any():
                            im[occ]=(im[occ].astype(np.float32)*0.44+ei[occ].astype(np.float32)*0.56).astype(np.uint8)
                if not i and getattr(self,'teeth',None) is not None and self.teeth_visible.get() and mode in ('lit','base','clay'):
                    tp=place(self.teeth_fit if wrapped else self.teeth.p,p.cfg['source_psr'])
                    ti,tf,tb,tdepth,_=render(self.teeth,tp,w,h,self.angles,zoom,local_mode,bounds=bounds,pan=self.pan,return_extra=True,cull=0)
                    tgood=tf>=0
                    tshow=tgood & ((face<0)|(tdepth>depth))
                    im[tshow]=ti[tshow]
                    if self.xray.get():
                        tocc=tgood & ~tshow
                        if tocc.any():
                            im[tocc]=(im[tocc].astype(np.float32)*0.44+ti[tocc].astype(np.float32)*0.56).astype(np.uint8)
                if self.side.get()=='Overlay' and not i:
                    d_pts=(self.donor_proxy_pts if self.donor_proxy_pts is not None else
                           (p.donor[self.proxy.source_indices] if hasattr(self.proxy,'source_indices') else p.donor))
                    d_pts=p.donor_transformed(d_pts)
                    d_spec=p.cfg['target_psr']
                    d_rot=Rotation.from_euler('xyz',d_spec['rotation'],degrees=True).as_matrix().astype(F32)
                    d_n=unit((self.proxy.n/np.asarray(d_spec['scale'],F32)) @ d_rot.T).astype(F32)
                    d_n=p.donor_normals_transformed(d_n)
                    overlay,of,_=render(self.proxy,d_pts,w,h,self.angles,zoom,'clay',normals=d_n,bounds=bounds,light_angle=self.light.get(),pan=self.pan,cull=1)
                    mask=of>=0
                    if mask.any():
                        a=float(np.clip(self.overlay_alpha.get(),0.0,1.0))
                        tint=np.clip(overlay[mask].astype(np.float32)*np.array([0.52,0.92,1.18],F32),0,255)
                        im[mask]=(im[mask].astype(np.float32)*(1.0-a)+tint*a).astype(np.uint8)
                if not i and self.xray.get():
                    rm=self.xray_depth.get()
                    max_xd=0.0 if rm>=119.5 else rm/1000.0
                    im=wireframe(q,p.wire_edges,depth,im,
                                 front_rgb=(140.0,234.0,212.0),front_alpha=0.28,
                                 hidden_rgb=(255.0,178.0,72.0),hidden_alpha=0.42,
                                 far_alpha=0.07,z_bias=0.0018,max_xray_depth=max_xd)
                if i: self.right_cache=(cache_key,(im,face,bary,depth,q))
                else: self.left_cache=(cache_key,(im,face,bary,depth,q))
            new_buffers[i]=(face,bary,q,surf,w/width,h/height)
            self.depths[i]=depth
            photo_key=(cache_key,width,height,fast_mode)
            if i:
                if not (reused and self.right_photo_key==photo_key and self.canvas_imgs[i] is not None):
                    self._set_canvas_image(i,cv,im,width,height)
                    self.right_photo_key=photo_key
            else:
                if not (reused and self.left_photo_key==photo_key and self.canvas_imgs[i] is not None):
                    self._set_canvas_image(i,cv,im,width,height)
                    self.left_photo_key=photo_key

            # Redraw lightweight vector overlays
            cv.delete('overlay')
            # Show pending source landmark point on Jason while waiting for Donor click
            if self.pending and self.pending[1] is not None and not i:
                src_p=np.asarray(self.pending[1],F32)
                if wrapped:
                    _,j=self.tree.query(src_p)
                    src_p=src_p+p.fit[j]-p.base.p[j]
                v=place(np.array([src_p]),spec)
                pix,_=camera(v,w,h,self.angles,zoom,bounds,self.pan)
                x,y=pix[0,0]/(w/width),pix[0,1]/(h/height)
                cv.create_oval(x-6,y-6,x+6,y+6,fill='#ff6b6b',outline='white',width=2,tags='overlay')
                cv.create_text(x+9,y-8,text=f'{self.pending[0]} (placed)',anchor='sw',fill='#ff9e9e',font=('Segoe UI',9,'bold'),tags='overlay')
            if self.pending and ((not i and self.pending[1] is None) or (i and self.pending[1] is not None)):
                cv.create_rectangle(2,2,width-2,height-2,outline=ui.ACCENT,width=2,tags='overlay')
                step_txt='Click Jason to place (Esc to cancel)' if not i else 'Click matching spot on Donor (Esc to cancel)'
                cv.create_text(12,12,text=f"{self.pending[0]}  •  {step_txt}",fill=ui.ACCENT,font=('Segoe UI',10,'bold'),anchor='nw',tags='overlay')
            # Subtle HUD badge on Jason viewport for active brush / X-Ray
            if not i and self.tool.get().endswith('brush'):
                mir='  •  Mirror' if self.symmetric.get() else ''
                xr=''
                if self.xray.get():
                    rm=self.xray_depth.get()
                    xr=f"  •  X-Ray ({'Full' if rm>=119.5 else f'{rm:.0f}mm'})"
                t_lbl=self.tool.get().replace(' brush','')
                if self.tool.get()=='Texture brush':
                    _,al=self._active_tex_layer()
                    if al:t_lbl=f"Tex [{al['name']}]"
                hud=f"{t_lbl} • {self.operation.get()}  |  R {self.radius.get():.0f}px  Str {self.flow.get():.0%}{mir}{xr}"
                cv.create_text(10,height-10,text=hud,fill='#ffd180' if self.xray.get() else '#c8d4dc',font=('Segoe UI',9),anchor='sw',tags='overlay')
            elif not i and self.xray.get() and self.tool.get()!='Align Donor':
                rm=self.xray_depth.get()
                cv.create_text(10,height-10,text=f"X-Ray Topo ({'Full' if rm>=119.5 else f'{rm:.0f}mm'})  •  Z to toggle",fill='#ffd180',font=('Segoe UI',9,'bold'),anchor='sw',tags='overlay')
            # 3D Transform Gizmo (Move / Rotate / Scale gimbals)
            if self.tool.get()=='Align Donor':
                t_key=self.gizmo_target.get()
                is_eye=self._is_eye_gizmo(t_key)
                is_head=self._is_head_gizmo(t_key)
                if (is_eye or is_head) and i==1:
                    self.gizmo_geoms[i]=None
                    cv.delete('gizmo')
                else:
                    if is_eye:
                        if t_key=='eyes_both':
                            c_loc=0.5*(self.eye_world_centers['L']+self.eye_world_centers['R'])
                        else:
                            c_loc=self.eye_world_centers['L' if t_key=='eye_L' else 'R']
                        pivot=place(np.array([c_loc],F32),p.cfg['source_psr'])[0]
                        g_rad=float(max(bounds[1]-bounds[0]))*0.18
                        g_mode='move' if self.gizmo_mode.get()=='rotate' else self.gizmo_mode.get()
                    elif is_head:
                        pos_h,_,_=p.final_head_xform()
                        c_loc=(p.head_xform_pivot()+pos_h).astype(F32)
                        pivot=place(np.array([c_loc],F32),p.cfg['source_psr'])[0]
                        g_rad=float(max(bounds[1]-bounds[0]))*0.34
                        g_mode=self.gizmo_mode.get()
                    else:
                        if t_key=='target_psr':
                            g_pts=(self.donor_proxy_pts if self.donor_proxy_pts is not None else
                                   (p.donor[self.proxy.source_indices] if hasattr(self.proxy,'source_indices') else p.donor))
                            g_pts=p.donor_transformed(g_pts)
                        else:
                            g_pts=place(p.base.p,p.cfg['source_psr'])
                        pivot=(g_pts.min(0)+g_pts.max(0))*0.5
                        g_rad=float(max(bounds[1]-bounds[0]))*0.36
                        g_mode=self.gizmo_mode.get()
                    geom=gz.build_gizmo(pivot,g_rad,g_mode,w,h,self.angles,zoom,bounds,self.pan,w/width,h/height)
                    self.gizmo_geoms[i]=geom
                    active_ax=self.gizmo_drag['axis'] if (self.gizmo_drag and self.gizmo_drag['view']==i) else None
                    rd=self.gizmo_readout if (self.gizmo_drag and self.gizmo_drag['view']==i) else None
                    gz.draw_gizmo(cv,geom,hover_axis=self.gizmo_hover[i],active_axis=active_ax,readout=rd)
                    if not i:
                        lbl_t={'target_psr':'Donor','head_xform':'Head + Eyes','source_psr':'Jason Base','eyes_both':'Both Eyes','eye_L':'Left Eye','eye_R':'Right Eye'}[t_key]
                        extra='  •  B: Sculpt' if is_head else ''
                        cv.create_text(10,height-10,text=f"Transform {lbl_t} • {g_mode.title()} (G/R/S){extra}",fill='#ffd166',font=('Segoe UI',9,'bold'),anchor='sw',tags='overlay')
            else:
                self.gizmo_geoms[i]=None
                cv.delete('gizmo')
        self.buffers=new_buffers
        self._redraw_all_marks()
        self._redraw_face_nodes_only()
        if self.brush_cursor and self.tool.get().endswith('brush'):
            self.paint_ring(*self.brush_cursor)

    def _redraw_all_marks(self):
        if not self.buffers or len(self.buffers)<2 or self.buffers[0] is None:return
        for i,cv in enumerate(self.views):
            self._draw_landmarks(i,cv)

    def _draw_landmarks(self,i,cv):
        cv.delete('marks')
        self.mark_screen[i]={}
        if not (self.show_marks.get() or self.tool.get()=='Pair landmarks'):return
        buf=self.buffers[i];depth=self.depths[i]
        if buf is None or depth is None:return
        face,bary,q,surf,fx,fy=buf
        h,w=face.shape
        zoom=self.zoom*min(w/.78,h)/min(w,h)
        bounds=self.source_bounds
        p=self.project
        wrapped=self.side.get()!='Template'
        spec=p.cfg['target_psr' if i else 'source_psr']
        selected=self.landmark.get()
        hovered=self.mark_drag['name'] if self.mark_drag else self.mark_hover
        show_all=self.mark_labels.get()
        marks=p.cfg['landmarks']
        if not marks:return
        # Batch project all landmark 3D coordinates in one vectorized call
        pts=[]
        for a in marks:
            if not i and wrapped:
                _,j=self.tree.query(a['source'])
                pts.append(np.asarray(a['source'])+p.fit[j]-p.base.p[j])
            else:
                pts.append(a['target' if i else 'source'])
        world_pts=place(np.asarray(pts,F32),spec)
        if i:
            world_pts=p.donor_transformed(world_pts)
        pix,_=camera(world_pts,w,h,self.angles,zoom,bounds,self.pan)
        for idx,a in enumerate(marks):
            name=a['name']
            x,y,z=float(pix[idx,0]/fx),float(pix[idx,1]/fy),float(pix[idx,2])
            is_hov=(name==hovered)
            is_sel=(name==selected)
            px,py=int(round(pix[idx,0])),int(round(pix[idx,1]))
            occluded=False
            if 0<=px<w and 0<=py<h and face[py,px]>=0:
                if z<depth[py,px]-.004:
                    occluded=True
            if occluded and not (is_sel or is_hov):
                continue
            self.mark_screen[i][name]=(x,y)
            num=str(idx+1)
            if is_hov:
                # Synced bright glowing halo in BOTH viewports
                cv.create_oval(x-12,y-12,x+12,y+12,outline='#ffffff',width=2,tags='marks')
                cv.create_oval(x-8,y-8,x+8,y+8,fill='#ffd166',outline='#101418',width=2,tags='marks')
                if self.mark_drag and self.mark_drag['view']==i:
                    cv.create_line(x-16,y,x-9,y,fill='#ffffff',width=1.5,tags='marks')
                    cv.create_line(x+9,y,x+16,y,fill='#ffffff',width=1.5,tags='marks')
                    cv.create_line(x,y-16,x,y-9,fill='#ffffff',width=1.5,tags='marks')
                    cv.create_line(x,y+9,x,y+16,fill='#ffffff',width=1.5,tags='marks')
                lbl=f'{num}: {name}'
                cv.create_text(x+13,y-10,text=lbl,anchor='sw',fill='#0c1014',font=('Segoe UI',9,'bold'),tags='marks')
                cv.create_text(x+12,y-11,text=lbl,anchor='sw',fill='#ffffff',font=('Segoe UI',9,'bold'),tags='marks')
            elif is_sel:
                cv.create_oval(x-9,y-9,x+9,y+9,outline='#ffd166',width=1.5,tags='marks')
                cv.create_oval(x-6,y-6,x+6,y+6,fill='#ffc857',outline='#14181e',width=1.5,tags='marks')
                lbl=f'{num}: {name}'
                cv.create_text(x+11,y-8,text=lbl,anchor='sw',fill='#0c1014',font=('Segoe UI',9,'bold'),tags='marks')
                cv.create_text(x+10,y-9,text=lbl,anchor='sw',fill='#ffe08a',font=('Segoe UI',9,'bold'),tags='marks')
            else:
                r=5.5
                fill='#2d9d82' if occluded else '#46e5be'
                cv.create_oval(x-r,y-r,x+r,y+r,fill=fill,outline='#14181e',width=1.5,tags='marks')
                cv.create_text(x+8,y-5,text=f'{num} {name}' if show_all else num,anchor='sw',
                               fill='#b8ced9' if show_all else '#93e8d2',font=('Segoe UI',8,'bold'),tags='marks')

    def interactive(self):
        self.moving=True
        if self.settle_timer:self.root.after_cancel(self.settle_timer)
        self.settle_timer=self.root.after(140,self.settle);self.schedule()

    def settle(self):
        self.moving=False;self.settle_timer=None;self.schedule()

    def start_orbit(self,e):
        if self.tool.get()=='Face Nodes' and e.widget is self.views[0]:
            hit_n=self._hit_face_node(e.x,e.y)
            if hit_n is not None:
                self.node_selected.set(hit_n)
                self._reset_selected_node(hit_n)
                return
        self.orbit_at=(e.x,e.y);self.cam_mode='orbit';e.widget.focus_set()

    def start_pan(self,e):
        self.orbit_at=(e.x,e.y);self.cam_mode='pan';e.widget.focus_set()
        e.widget.configure(cursor='fleur')

    def start_zoom_drag(self,e):
        self.orbit_at=(e.x,e.y);self.cam_mode='zoom';e.widget.focus_set()

    def end_cam(self,e=None):
        self.cam_mode=None;self.orbit_at=None;self._update_cursors()

    def cam_motion(self,e):
        state=getattr(e,'state',0)
        if state & 1:
            self.pan_drag(e)
        elif state & 4:
            self.zoom_drag(e)
        else:
            self.orbit(e)

    def orbit(self,e):
        if self.orbit_at is None:self.orbit_at=(e.x,e.y);return
        x,y=self.orbit_at;self.orbit_at=(e.x,e.y)
        self.angles[0]+=(e.x-x)*.45
        self.angles[1]=float(np.clip(self.angles[1]+(e.y-y)*.45,-85,85))
        self.interactive()

    def pan_drag(self,e):
        if self.orbit_at is None:self.orbit_at=(e.x,e.y);return
        x,y=self.orbit_at;self.orbit_at=(e.x,e.y)
        self.pan+=[(e.x-x)/max(1,e.widget.winfo_width()),(e.y-y)/max(1,e.widget.winfo_height())]
        self.interactive()

    def zoom_drag(self,e):
        if self.orbit_at is None:self.orbit_at=(e.x,e.y);return
        x,y=self.orbit_at;self.orbit_at=(e.x,e.y)
        dy=y-e.y
        new=float(np.clip(self.zoom*(1.008**dy),.25,9))
        self.pan=self.pan*new/self.zoom;self.zoom=new
        self.interactive()

    def wheel(self,e):
        state=getattr(e,'state',0)
        steps=e.delta/120
        if self.tool.get()=='Face Nodes' and e.widget is self.views[0] and (state & 5):
            nm=self._hit_face_node(e.x,e.y) or self.node_selected.get()
            if nm:
                self.node_selected.set(nm)
                self.checkpoint()
                cur=self.project.get_face_node(nm)
                if state & 4:
                    self.project.set_face_node(nm,tilt=cur['tilt']+steps*1.5,mirror=self.node_mirror.get())
                else:
                    self.project.set_face_node(nm,scale=cur['scale']+steps*0.05,mirror=self.node_mirror.get())
                self.project.apply_mask();self._bump_geom();self.update_eyes();self.cache=None
                self._sync_node_ui();self.schedule();self.schedule_material(260)
                return 'break'
        if self.tool.get().endswith('brush'):
            if state & 4:
                self.bump_radius(steps*5);return 'break'
            if state & 1:
                self.flow.set(float(np.clip(round(self.flow.get()+steps*.05,2),.01,1.0)))
                self.schedule();return 'break'
        new=float(np.clip(self.zoom*(1.14**steps),.25,9))
        anchor=np.array([e.x/max(1,e.widget.winfo_width())-.5,e.y/max(1,e.widget.winfo_height())-.5])
        self.pan=anchor-(anchor-self.pan)*new/self.zoom;self.zoom=new;self.interactive()

    def preset(self,angle):self.angles=[float(angle),0.];self.schedule()
    def front(self):self.angles=[0.,0.];self.pan=np.zeros(2);self.zoom=1.;self.schedule()

    def focus_view(self,i=None):
        if self.selected_view is not None:
            for frame in self.view_frames:frame.pack_forget()
            for frame in self.view_frames:frame.pack(side='left',fill='both',expand=True)
            self.selected_view=None
        else:
            self.selected_view=getattr(self,'hover_view',0) if i is None else i
            self.view_frames[1-self.selected_view].pack_forget()
        self.right_photo_key=None
        self.schedule()

    def state(self):return copy.deepcopy(self.project.cfg),self.project.mask.copy(),self.project.paint.copy(),self.project.sculpt.copy()
    def checkpoint(self):
        self.undo=(self.undo+[self.state()])[-32:];self.redo.clear();self.dirty=True;self.title()
        self.defer_recovery()

    def restore(self,redo):
        src,dst=(self.redo,self.undo) if redo else (self.undo,self.redo)
        if not src:return
        p=self.project
        prev_cfg=p.cfg
        prev_mask=p.mask;prev_sculpt=p.sculpt
        dst.append(self.state());p.cfg,p.mask,p.paint,p.sculpt=src.pop()
        self.pending=None
        need_rebuild=(
            prev_cfg.get('landmarks')!=p.cfg.get('landmarks') or
            prev_cfg.get('source_psr')!=p.cfg.get('source_psr') or
            prev_cfg.get('target_psr')!=p.cfg.get('target_psr')
        )
        geom_changed=(
            need_rebuild or
            prev_cfg.get('strength')!=p.cfg.get('strength') or
            prev_cfg.get('final_head_xform')!=p.cfg.get('final_head_xform') or
            prev_cfg.get('face_nodes')!=p.cfg.get('face_nodes') or
            not np.array_equal(prev_mask,p.mask) or
            not np.array_equal(prev_sculpt,p.sculpt)
        )
        p._node_delta_cache=None
        self.strength_var.set(float(p.cfg.get('strength',1.0)))
        self.strength_lbl.set(f"{self.strength_var.get():.0%}")
        if need_rebuild:
            p.rebuild()
            self.source_bounds=(p.source.min(0),p.source.max(0))
            self.rig_transform_cache.clear();self.right_cache=None;self.right_photo_key=None
            self._bump_geom();self.cache=None;self.update_eyes()
        elif geom_changed:
            p.apply_mask();self._bump_geom();self.cache=None;self.update_eyes()
        else:
            self.update_eyes()
        self.update_eye_texture();self._sync_eye_sliders();self._update_psr_readout();self._sync_node_ui()
        self.refresh_controls();self.refresh_material();self.dirty=True;self.title();self.defer_recovery()

    def schedule_material(self,delay_ms=450):
        if self.material_timer:self.root.after_cancel(self.material_timer)
        self.material_timer=self.root.after(delay_ms,self._run_scheduled_material)

    def _run_scheduled_material(self):
        self.material_timer=None
        self.refresh_material()

    def refresh_material(self):
        if self.material_timer:self.root.after_cancel(self.material_timer);self.material_timer=None
        self.generation+=1;self.wanted=True
        self.jobs.set('Updating texture preview…');self.schedule();self.pump()

    def pump(self):
        if self.job_timer:self.root.after_cancel(self.job_timer);self.job_timer=None
        if self.job and self.job.done():
            completed=self.job;self.job=None
            try:
                token,bake,col,norm=completed.result()
                if token==self.generation:
                    self.cache,self.color,self.normal=bake,col,norm;self.jobs.set('');self.schedule()
                    if self.deferred:
                        cb=self.deferred;self.deferred=None;self.root.after_idle(cb)
            except Exception as exc:self.jobs.set('Preview failed');self.deferred=None;self.note(str(exc))
        if self.wanted and self.job is None:
            self.wanted=False;p=copy.copy(self.project);p.cfg=copy.deepcopy(p.cfg);p.paint=p.paint.copy()
            def run(token,cache):
                bake=transfer(p) if cache is None else cache
                return token,bake,*compose(p,bake)
            self.job=self.worker.submit(run,self.generation,self.cache)
        if self.job:self.job_timer=self.root.after(60,self.pump)

    def material_ready(self,callback):
        if self.material_timer:
            self.root.after_cancel(self.material_timer);self.material_timer=None
            self.refresh_material()
        if self.wanted or self.job or self.color is None:
            self.deferred=callback
            if self.job is None:self.refresh_material()
            self.note('Finishing the texture preview before export…');return False
        return True

    def recalc(self):
        self.project.rebuild();self.source_bounds=(self.project.source.min(0),self.project.source.max(0))
        self.rig_transform_cache.clear();self.right_cache=None;self.right_photo_key=None
        self._bump_geom();self.update_eyes();self.cache=None;self.refresh_material()

    def leave(self):
        if not self.dirty:return True
        ans=messagebox.askyesnocancel('Jasonifier','Save this project before closing it?')
        if ans:self.save()
        elif ans is False:self.clear_recovery()
        return ans is not None

    def recovery_path(self):return self.project.path.with_suffix(f'.recovery{self.project.project_ext}')
    def defer_recovery(self):
        if self.recovery_timer:self.root.after_cancel(self.recovery_timer)
        self.recovery_timer=self.root.after(1400,self.recover_save)
    def recover_save(self):
        self.recovery_timer=None
        if self.drag:self.defer_recovery();return
        if self.dirty:
            try:copy.copy(self.project).save(self.recovery_path())
            except OSError as exc:self.note(f'Recovery copy unavailable • {exc}')
    def clear_recovery(self):
        if self.recovery_timer:self.root.after_cancel(self.recovery_timer);self.recovery_timer=None
        self.recovery_path().unlink(missing_ok=True)
    def remember(self):
        self.settings.setdefault('views',{})[str(self.project.path)]=dict(
            angles=list(self.angles),zoom=self.zoom,pan=self.pan.tolist(),radius=self.radius.get(),
            flow=self.flow.get(),mirror=self.symmetric.get())
        if self.root.state()=='normal':self.settings['geometry']=self.root.winfo_geometry().split('+')[0]
        ui.put_prefs(self.settings)
    def close(self):
        if not self.leave():return
        self.remember();self.worker.shutdown(wait=False,cancel_futures=True);self.root.destroy()
    def save(self):
        self.project.save();self.clear_recovery();self.dirty=False;self.title();self.remember();self.note(f'Saved {self.project.path.name}')
    def save_as(self):
        ext=self.project.project_ext
        ft=[('Luciafier project','*.lsnf'),('Jasonifier project','*.jsnf')] if ext=='.lsnf' else [('Jasonifier project','*.jsnf'),('Luciafier project','*.lsnf')]
        f=filedialog.asksaveasfilename(defaultextension=ext,filetypes=ft)
        if f:
            old=self.recovery_path();prior=self.project.path.parent;self.project.save(f)
            for cfg,*_ in self.undo+self.redo:
                for k in ('base','eyes','target'):cfg[k]=relative((prior/cfg[k]).resolve(),self.project.path.parent)
                for layer in cfg['layers']:
                    if layer.get('file'):layer['file']=relative((prior/layer['file']).resolve(),self.project.path.parent)
            old.unlink(missing_ok=True);self.save()
    def open(self):
        f=filedialog.askopenfilename(filetypes=[('Jasonifier / Luciafier projects','*.jsnf *.lsnf'),('Jasonifier (.jsnf)','*.jsnf'),('Luciafier (.lsnf)','*.lsnf')])
        if f:self.open_path(f)
    def open_path(self,f):
        if not self.leave():return
        self.remember();self.project=Project(f);self.load_state();self.offer_recovery()
    def offer_recovery(self):
        r=self.recovery_path();path=self.project.path
        if r.exists() and r.stat().st_mtime>path.stat().st_mtime:
            if messagebox.askyesno('Recover edits',f'Restore unsaved edits for {path.name}?',parent=self.root):
                self.project=Project(r);self.project.path=path;self.load_state();self.dirty=True;self.title()
    def _choose_character(self):
        choice={'val':None}
        win=tk.Toplevel(self.root);win.title('New Project — Choose Character')
        win.transient(self.root);win.configure(background=ui.PANEL);win.resizable(False,False)
        frm=ttk.Frame(win,padding=18);frm.pack(fill='both',expand=True)
        ttk.Label(frm,text='Which GTA VI protagonist is this face for?',font=('Segoe UI',10,'bold')).pack(anchor='w',pady=(0,12))
        row=ttk.Frame(frm);row.pack(fill='x')
        def pick(c):
            choice['val']=c;win.destroy()
        ttk.Button(row,text='Jason (.jsnf)',command=lambda:pick('jason'),style='Accent.TButton',width=18).pack(side='left',padx=(0,8),ipady=6)
        ttk.Button(row,text='Lucia (.lsnf)',command=lambda:pick('lucia'),style='Accent.TButton',width=18).pack(side='left',ipady=6)
        ttk.Button(frm,text='Cancel',command=win.destroy,style='Small.TButton').pack(anchor='e',pady=(12,0))
        win.bind('<Escape>',lambda _:win.destroy())
        win.grab_set();win.update_idletasks()
        x=self.root.winfo_rootx()+(self.root.winfo_width()-win.winfo_width())//2
        y=self.root.winfo_rooty()+(self.root.winfo_height()-win.winfo_height())//2
        win.geometry(f'+{max(0,x)}+{max(0,y)}')
        self.root.wait_window(win)
        return choice['val']

    def new(self):
        char=self._choose_character()
        if not char:return
        donor=filedialog.askopenfilename(
            title=f'Choose donor head for {"Lucia" if char=="lucia" else "Jason"}',
            filetypes=[
                ('3D Models','*.glb *.gltf *.fbx *.obj *.ply *.stl *.dae *.usd *.usdc *.usda *.abc *.blend'),
                ('glTF / GLB','*.glb *.gltf'),
                ('FBX','*.fbx'),
                ('Wavefront OBJ','*.obj'),
                ('PLY / STL','*.ply *.stl'),
                ('All files','*.*'),
            ],
        )
        if not donor or not self.leave():return
        if char=='lucia':
            tpl=LUCIA_TEMPLATE
            ext,ft,title='.lsnf',[('Luciafier project','*.lsnf')],'Create Luciafier project'
        else:
            tpl=JASON_TEMPLATE if JASON_TEMPLATE.is_file() else EXAMPLE
            ext,ft,title='.jsnf',[('Jasonifier project','*.jsnf')],'Create Jasonifier project'
        dest=filedialog.asksaveasfilename(title=title,defaultextension=ext,filetypes=ft)
        if not dest:return
        cfg=json.loads(tpl.read_text('utf-8'))
        cfg['format']='Luciafier' if char=='lucia' else 'Jasonifier'
        cfg['character']=char
        base_abs=(tpl.parent/cfg['base']).resolve()
        s=Surface(GLB(base_abs));t=load_surface(donor)
        folder=Path(dest).parent
        for k in ['base','eyes']:cfg[k]=relative((tpl.parent/cfg[k]).resolve(),folder)
        cfg['target']=relative(donor,folder)
        scale=float(np.ptp(s.p[:,1]))/max(float(np.ptp(t.p[:,1])),1e-5);center=lambda a:(a.min(0)+a.max(0))/2
        shift=center(s.p)-center(t.p)*scale
        cfg['source_psr']=dict(position=[0]*3,rotation=[0]*3,scale=[1]*3)
        cfg['target_psr']=dict(position=shift.tolist(),rotation=[0]*3,scale=[float(scale)]*3)
        for a in cfg['landmarks']:a['target']=((np.array(a['source'])-shift)/scale).tolist()
        cfg['geometry_mask']=cfg['texture_mask']=None;cfg.pop('sculpt_offsets',None)
        cfg['layers']=[dict(name='Donor color',kind='transfer',opacity=1.,enabled=True)]
        Path(dest).write_text(json.dumps(cfg,indent=2),'utf-8');self.project=Project(dest);self.load_state()
        self.note(f'New {self.project.character_label} project created. Place the donor landmarks before using the fit.')
    def export(self):
        if not self.material_ready(self.export):return
        dest=filedialog.askdirectory(title='Export fitted head, eyes and maps')
        if dest:
            write_assets(self.project,dest,self.color,self.normal);self.note(f'Exported models and texture maps to {dest}')

    def inject_game(self):
        if not self.material_ready(self.inject_game):return
        prof=gi.CHARACTER_PROFILES.get(self.project.character,gi.CHARACTER_PROFILES['jason'])
        win=tk.Toplevel(self.root);win.title(f'Inject {prof["label"]} into GTA VI')
        win.transient(self.root);win.configure(background=ui.PANEL);win.resizable(False,False)
        frm=ttk.Frame(win,padding=14);frm.pack(fill='both',expand=True)

        ttk.Label(frm,text=f'GTA VI Game Folder — Target: {prof["label"]}',font=('Segoe UI',10,'bold')).pack(anchor='w')
        def_gd=str(gi.DEFAULT_GAME_DIR) if (str(gi.DEFAULT_GAME_DIR) and gi.DEFAULT_GAME_DIR.is_dir()) else ''
        g_var=tk.StringVar(value=self.settings.get('game_dir',def_gd))
        grow=ttk.Frame(frm);grow.pack(fill='x',pady=(3,8))
        ttk.Entry(grow,textvariable=g_var,width=54).pack(side='left',fill='x',expand=True,padx=(0,6))
        def browse():
            d=filedialog.askdirectory(title='Select GTA VI Game folder (containing packs.rpf)',initialdir=g_var.get() or None,parent=win)
            if d:g_var.set(d);update_bak_lbl()
        ttk.Button(grow,text='Browse…',command=browse,style='Small.TButton').pack(side='right')

        v_mesh=tk.BooleanVar(value=True)
        v_htex=tk.BooleanVar(value=True)
        eye_supported=self.project.character in gi.EYE_SUPPORTED
        v_etex=tk.BooleanVar(value=eye_supported)
        ttk.Checkbutton(frm,text=f'Inject {prof["label"]} {prof["mesh_desc"]}',variable=v_mesh).pack(anchor='w',pady=2)
        ttk.Checkbutton(frm,text=f'Inject Head Base Color & Normal ({prof["head_tex_desc"]})',variable=v_htex).pack(anchor='w',pady=2)
        ttk.Checkbutton(frm,text=f'Inject Eye Color ({prof["eye_tex_desc"]})',variable=v_etex,
                        state='normal' if eye_supported else 'disabled').pack(anchor='w',pady=2)
        eye_note=('Jason preset 116. Default restores stock. Old Jason iris texture edits are restored from verified backups if needed. Other NPCs sharing the preset may be affected.'
                  if self.project.character=='jason' else 'Lucia iris-only diffuse editing. Alpha and outside-iris blocks preserved. Default restores original texture. Preview is approximate.')
        ttk.Label(frm,text=eye_note,style='Muted.TLabel',wraplength=460).pack(anchor='w',padx=(22,0),pady=(0,2))

        bak_lbl=tk.StringVar(value='')
        ttk.Label(frm,textvariable=bak_lbl,foreground=ui.ACCENT,wraplength=460).pack(anchor='w',pady=(8,6))
        prog_lbl=tk.StringVar(value='Ready. Make sure GTA VI / Victory is closed before injecting.')
        ttk.Label(frm,textvariable=prog_lbl,style='Muted.TLabel',wraplength=460).pack(anchor='w',pady=(0,10))

        btns=ttk.Frame(frm);btns.pack(fill='x')
        restore_btn=ttk.Button(btns,text='Restore Original Backup',style='Small.TButton')
        restore_btn.pack(side='left')
        def restore_iris_only():
            if not messagebox.askyesno('Restore Iris Only',f'Restore {prof["label"]}’s stock eye color without touching meshes or head textures?',parent=win):return
            try:
                gi.restore_eye_color(g_var.get().strip(),self.project.character)
                messagebox.showinfo('Restored',f'{prof["label"]} stock eye color restored. Other game files unchanged.',parent=win)
            except Exception as exc:messagebox.showerror('Restore failed',str(exc),parent=win)
        if eye_supported:ttk.Button(btns,text='Restore Iris Only',command=restore_iris_only,style='Small.TButton').pack(side='left',padx=4)
        ttk.Button(btns,text='Cancel',command=win.destroy,style='Small.TButton').pack(side='right',padx=(6,0))
        go_btn=ttk.Button(btns,text='Inject Now',style='Accent.TButton')
        go_btn.pack(side='right')

        def update_bak_lbl(*_):
            gd=g_var.get().strip()
            if gd and gi.has_backup(gd):
                bak_lbl.set(f'Backup found: {gi.backup_dir(gd)} (stock originals are safely preserved)')
                restore_btn.configure(state='normal')
            else:
                bak_lbl.set('Automatic stock backup will be created in <Game>\\Jasonifier_Backup before patching.')
                restore_btn.configure(state='disabled')
        g_var.trace_add('write',update_bak_lbl);update_bak_lbl()

        def do_restore():
            gd=g_var.get().strip()
            if not messagebox.askyesno('Restore Backup',f'Restore all original backed-up game slices (including eye presets) in:\n{gd}?',parent=win):return
            try:
                n=gi.restore_backup(gd)
                self.note(f'Restored {n} original game slices from backup.')
                messagebox.showinfo('Restored',f'Successfully restored {n} original slices in {gd}.',parent=win)
                update_bak_lbl()
            except Exception as exc:
                messagebox.showerror('Restore failed',str(exc),parent=win)

        def do_inject():
            gd=g_var.get().strip()
            if not (v_mesh.get() or v_htex.get() or v_etex.get()):
                messagebox.showwarning('Nothing selected','Select at least one item to inject.',parent=win);return
            self.settings['game_dir']=gd;ui.put_prefs(self.settings)
            go_btn.configure(state='disabled');restore_btn.configure(state='disabled')
            def log(msg):
                prog_lbl.set(msg);win.update_idletasks();win.update()
            try:
                summary=gi.inject_project(
                    self.project,gd,self.color,self.normal,
                    inject_meshes=v_mesh.get(),inject_head_tex=v_htex.get(),inject_eye_tex=v_etex.get(),log=log
                )
                update_bak_lbl()
                self.note(f'Injected {self.project.path.stem} into GTA VI ({len(summary)} targets patched).')
                messagebox.showinfo('Injection Complete',
                                    'Successfully injected into GTA VI!\n\n'+'\n'.join(summary)+
                                    f'\n\nBackup saved in:\n{gi.backup_dir(gd)}',parent=win)
                win.destroy()
            except Exception as exc:
                go_btn.configure(state='normal');update_bak_lbl()
                prog_lbl.set(f'Error: {exc}')
                messagebox.showerror('Injection Failed',str(exc),parent=win)

        restore_btn.configure(command=do_restore)
        go_btn.configure(command=do_inject)

    def restore_game_backup(self):
        def_gd=str(gi.DEFAULT_GAME_DIR) if (str(gi.DEFAULT_GAME_DIR) and gi.DEFAULT_GAME_DIR.is_dir()) else ''
        gd=self.settings.get('game_dir',def_gd)
        if not gi.has_backup(gd):
            gd=filedialog.askdirectory(title='Select GTA VI Game folder containing Jasonifier_Backup',initialdir=gd or None)
            if not gd:return
        if not gi.has_backup(gd):
            messagebox.showinfo('No Backup',f'No Jasonifier_Backup found in:\n{gd}',parent=self.root);return
        if not messagebox.askyesno('Restore Backup',f'Restore all original backed-up game slices (including eye presets) in:\n{gd}?',parent=self.root):return
        n=gi.restore_backup(gd)
        self.note(f'Restored {n} original game slices in {gd}.')
        messagebox.showinfo('Restored',f'Successfully restored {n} original slices in {gd}.',parent=self.root)

    def change_tool(self):
        self._cleanup_tool_state()
        self._sync_tool_buttons();self.tool_context();self._update_cursors()
        t=self.tool.get()
        if t=='Pair landmarks':
            if self.display.get() in ('Geometry mask','Texture mask'):self.display.set('Lit')
            if self.selected_view is not None:self.focus_view()
            self.pending=None
            self.note('Landmarks   •   Click Jason then Donor to add a custom landmark   •   Drag any pin to adjust')
            self.schedule()
        elif t=='Align Donor':
            self._sync_gizmo_buttons();self._update_psr_readout()
            if self._is_eye_gizmo():
                self.eyes_visible.set(True)
                self.side.set('Wrapped')
            elif self._is_head_gizmo():
                self.side.set('Wrapped')
            else:
                self.side.set('Overlay')
            if self.display.get() in ('Geometry mask','Texture mask'):self.display.set('Lit')
            if self._is_head_gizmo():
                self.note('Transform Head + Eyes   •   G: Move   •   R: Rotate   •   S: Scale (Shift=uniform)   •   B: back to Sculpt')
            else:
                self.note('Align Gizmo   •   G: Move   •   R: Rotate   •   S: Scale   •   Drag RGB handles or drag outside to orbit')
            self.schedule()
        elif t.endswith('brush'):
            sculpt=t=='Sculpt brush'
            self.pose.set('Neutral')
            ops=SCULPT_OPS if sculpt else MASK_OPS
            self._build_op_buttons(ops)
            if sculpt:
                self.mask_actions.pack_forget()
            else:
                if t=='Texture brush':
                    self.tex_layer_frame.pack(fill='x',before=self.mask_actions.winfo_children()[1])
                    self._sync_tex_layer_combo()
                else:
                    self.tex_layer_frame.pack_forget()
                self.mask_actions.pack(fill='x',pady=(2,0))
            if self.operation.get() not in ops:self.operation.set('Conform' if sculpt else 'Subtract')
            self.side.set('Wrapped')
            self.display.set('Clay' if sculpt else 'Geometry mask' if t.startswith('Geometry') else 'Texture mask')
            self.brush_hint()
            self.tabs[0].attach();self.tabs[0].refresh(reset_scroll=True)
            self.note('Drag on Jason   •   Shift: smooth   •   Ctrl: invert   •   V: toggle Lit/Mask   •   O: overlay')
            self.schedule()
        else:
            if self.side.get() in ('Overlay','Template'):self.side.set('Wrapped')
            if self.display.get() in ('Geometry mask','Texture mask'):self.display.set('Lit')
            self.note('Inspect   •   Left-drag to orbit   •   Click Jason to see skin weights.')
            self.schedule()

    def brush_hint(self):
        hints={'Topo Fit':'Project vertices onto the Donor surface along normals while relaxing topology flow. Hold Ctrl to mix back toward Jason’s base.',
               'Conform':'Mix Jason’s vertex coordinates directly toward the aligned Donor mesh. Hold Ctrl to mix back toward Jason’s base.',
               'To Base':'Mix Jason’s vertex coordinates directly back toward Jason’s unmodified base mesh. Hold Ctrl to conform to Donor.',
               'Relax':'Even out spacing along the surface while preserving its overall shape.',
               'Grab':'Drag a patch of skin in the plane of the current view. Orbit to move along another axis.',
               'Inflate':'Push outward along the surface normals. Hold Ctrl to deflate.',
               'Deflate':'Push inward along the surface normals. Hold Ctrl to inflate.',
               'Restore':'Brush back toward the RBF wrapped surface before sculpting/mixing.',
               'Smooth':'Soften bumps using connected neighboring vertices.' if self.tool.get()=='Sculpt brush' else 'Soften transitions in the painted influence.',
               'Add':'Increase influence under the brush.','Subtract':'Reduce influence under the brush.',
               'Erase':'Clear the influence under the brush.'}
        self.brush_tip.set(hints.get(self.operation.get(),''))

    def _on_mark_list_select(self, _e=None):
        sel=self.mark_list.curselection()
        if not sel:return
        names=[l['name'] for l in self.project.cfg['landmarks']]
        if 0<=sel[0]<len(names):
            name=names[sel[0]]
            self.landmark.set(name)
            self._redraw_all_marks()
            self.note(f'Selected landmark: {name}   •   Drag its pin in either view or click Replace.')

    def _next_custom_name(self, side_prefix=''):
        existing=set(l['name'] for l in self.project.cfg['landmarks'])
        n=1
        while True:
            base=f'Custom {n}'
            if side_prefix:
                cand=f'{side_prefix} {base}'
                opp=f"{'R' if side_prefix=='L' else 'L'} {base}"
                if cand not in existing and opp not in existing:
                    return cand
            else:
                if base not in existing and f'L {base}' not in existing and f'R {base}' not in existing:
                    return base
            n+=1

    def quick_new_point(self):
        self.begin_pair(self._next_custom_name(),is_new=True)

    def rename_point(self):
        old=self.landmark.get()
        if not old:return
        new=simpledialog.askstring('Rename landmark','New landmark name:',initialvalue=old,parent=self.root)
        if not new or new==old:return
        if any(a['name']==new for a in self.project.cfg['landmarks']):
            raise ValueError('Choose a unique landmark name')
        self.checkpoint()
        for a in self.project.cfg['landmarks']:
            if a['name']==old:a['name']=new
        self.landmark.set(new);self.refresh_controls();self._redraw_all_marks()

    def _mirror_name(self, name):
        if name.startswith('L '):return 'R '+name[2:]
        if name.startswith('R '):return 'L '+name[2:]
        if name.endswith(' L'):return name[:-2]+' R'
        if name.endswith(' R'):return name[:-2]+' L'
        return None

    def _hit_landmark(self, x, y, i, radius=13.0):
        best,best_d=None,radius
        for name,(mx,my) in self.mark_screen[i].items():
            d=((x-mx)**2+(y-my)**2)**0.5
            if d<best_d:
                best,best_d=name,d
        return best

    def _mirror_source(self, coords):
        c=np.asarray(coords,float)
        mir=np.array([-c[0],c[1],c[2]])
        _,j=self.tree.query(mir)
        return self.project.base.p[j].tolist()

    def _mirror_target(self, coords):
        if self.proxy_tree is None:return None
        p=self.project
        c=np.asarray(coords,float).reshape(1,3)
        w=psr_inverse(place(c,p.cfg['target_psr']),p.cfg['source_psr'])[0]
        mir_w=np.array([[-w[0],w[1],w[2]]],float)
        mir_t=psr_inverse(place(mir_w,p.cfg['source_psr']),p.cfg['target_psr'])[0]
        _,j=self.proxy_tree.query(mir_t)
        return self.proxy.p[j].tolist()

    def _set_landmark_coord(self, name, view_idx, coords):
        key='target' if view_idx else 'source'
        rows=self.project.cfg['landmarks']
        row=next((a for a in rows if a['name']==name),None)
        if row is None:return
        row[key]=np.asarray(coords,float).tolist()
        # Optional L <-> R symmetry mirroring onto the mesh surface
        if self.mark_mirror.get():
            mname=self._mirror_name(name)
            mrow=next((a for a in rows if a['name']==mname),None) if mname else None
            if mrow is not None:
                if not view_idx:
                    mrow['source']=self._mirror_source(coords)
                else:
                    mt=self._mirror_target(coords)
                    if mt is not None:mrow['target']=mt

    def new_point(self):
        name=simpledialog.askstring('Add custom landmark','Landmark name (prefix with "L " or "R " to auto-mirror):',parent=self.root)
        if name:
            name=name.strip()
            if not name:return
            if name in self.landbox['values']:raise ValueError('Choose a unique landmark name')
            self.begin_pair(name,is_new=True)

    def begin_pair(self,name,is_new=False):
        if self.tool.get()!='Pair landmarks':
            self.tool.set('Pair landmarks');self._sync_tool_buttons();self.tool_context();self._update_cursors()
        if self.display.get() in ('Geometry mask','Texture mask'):self.display.set('Lit')
        if self.selected_view is not None:self.focus_view()
        self.pending=[name,None,bool(is_new)]
        action='Add' if is_new else 'Replace'
        self.note(f'{action} {name}   •   Click Jason then Donor (Esc to cancel)')
        self.schedule()

    def pick_existing(self):
        if self.landmark.get():self.begin_pair(self.landmark.get(),is_new=False)
    def remove_point(self):
        p=self.project
        if len(p.cfg['landmarks'])<=4:return
        self.checkpoint();p.cfg['landmarks']=[a for a in p.cfg['landmarks'] if a['name']!=self.landmark.get()]
        self.pending=None;self.mark_hover=None;self.refresh_controls();self.recalc()

    def hit(self,e,i):
        face,bary,q,s,fx,fy=self.buffers[i];x,y=int(e.x*fx),int(e.y*fy)
        if not (0<=y<face.shape[0] and 0<=x<face.shape[1]) or face[y,x]<0:return None
        return face[y,x],bary[y,x]

    def press(self,e,i):
        e.widget.focus_set()
        if self.material_timer:self.root.after_cancel(self.material_timer);self.material_timer=None
        # In Align Donor mode, grab gizmo handle if hit; otherwise Left-drag orbits!
        if self.tool.get()=='Align Donor':
            geom=self.gizmo_geoms[i]
            ax=gz.hit_test(geom,e.x,e.y)
            if ax is not None:
                p=self.project;t_key=self.gizmo_target.get()
                self.gizmo_saved=self.state()
                face,bary,q,s,fx,fy=self.buffers[i]
                w,h=face.shape[1],face.shape[0]
                zoom=self.zoom*min(w/.78,h)/min(w,h)
                if self._is_eye_gizmo(t_key):
                    off=copy.deepcopy(self._eye_offset_cfg())
                    start_spec=dict(position=[0.,0.,0.],rotation=[0.,0.,0.],scale=[float(off['scale'])]*3)
                    head_start=None
                    c_local=np.zeros(3)
                elif self._is_head_gizmo(t_key):
                    pos_h,rot_h,sc_h=p.final_head_xform()
                    head_start=dict(position=pos_h.tolist(),rotation=rot_h.tolist(),scale=sc_h.tolist())
                    start_spec=dict(position=[0.,0.,0.],rotation=rot_h.tolist(),scale=sc_h.tolist())
                    off=None
                    c_local=np.zeros(3)
                else:
                    src_pts=p.target.p if t_key=='target_psr' else p.base.p
                    c_local=(src_pts.min(0)+src_pts.max(0))*0.5
                    start_spec=copy.deepcopy(p.cfg[t_key])
                    off=None;head_start=None
                self.gizmo_drag=dict(
                    view=i,axis=ax,target=t_key,start_spec=start_spec,eye_start=off,head_start=head_start,
                    c_local=c_local,pivot=geom['pivot'].copy(),geom=geom,
                    start_xy=(e.x,e.y),w=w,h=h,zoom=zoom,fx=fx,fy=fy
                )
                self.gizmo_readout=None
                return
            self.inspect_drag=[e.x,e.y,i,False]
            self.orbit_at=(e.x,e.y)
            return
        # In Face Nodes (Sims) mode: grab any node pin on the left viewport to shape in 3D!
        if self.tool.get()=='Face Nodes':
            if not i:
                pin=self._hit_face_node(e.x,e.y)
                if pin is not None:
                    self.node_selected.set(pin)
                    self._sync_node_ui()
                    p=self.project
                    buf=self.buffers[0]
                    face,bary,q,s,fx,fy=buf
                    h,w=face.shape
                    zoom=self.zoom*min(w/.78,h)/min(w,h)
                    scale=min(w,h)*0.90*zoom/max(self.source_bounds[1]-self.source_bounds[0])
                    view_rot=Rotation.from_euler('yx',self.angles,degrees=True).as_matrix()
                    spec=p.cfg['source_psr']
                    obj_rot=Rotation.from_euler('xyz',spec['rotation'],degrees=True).as_matrix()
                    # Maps screen pixel delta (dx_px, dy_px) -> head-local (pre-source_psr) 3D delta
                    scr_to_loc=(np.diag([fx,-fy,0.0]) @ view_rot @ obj_rot @ np.diag(1.0/np.array(spec['scale'],float)))/scale
                    meta=p._face_nodes_meta_map[pin]
                    w_xf=float((p.protect*p.mask)[meta['v_idx']])
                    eff_s=max(float((p.sculpt_guard*p.mask)[meta['v_idx']]),0.05)
                    self.node_drag=dict(
                        name=pin,saved=self.state(),start_xy=(e.x,e.y),
                        start_cfg=p.get_face_node(pin),scr_to_loc=scr_to_loc,
                        w_xf=w_xf,eff_s=eff_s,moved=False,
                    )
                    self.node_hover=pin;self.node_readout=None
                    self._redraw_face_nodes_only()
                    self.note(f'Shaping {pin}   •   Drag to move • Hold Shift to Size/Puff • Right-click to reset')
                    return
            self.inspect_drag=[e.x,e.y,i,False]
            self.orbit_at=(e.x,e.y)
            return
        # In Inspect mode, Left-drag orbits and Left-click inspects a vertex.
        if self.tool.get()=='Inspect':
            self.inspect_drag=[e.x,e.y,i,False]
            self.orbit_at=(e.x,e.y)
            return
        # In Pair landmarks mode: grab existing pin to drag when not actively placing a landmark!
        if self.tool.get()=='Pair landmarks':
            pin=self._hit_landmark(e.x,e.y,i) if self.pending is None else None
            if pin is not None:
                self.landmark.set(pin)
                names=[l['name'] for l in self.project.cfg['landmarks']]
                if pin in names:
                    idx=names.index(pin)
                    self.mark_list.selection_clear(0,'end');self.mark_list.selection_set(idx);self.mark_list.see(idx)
                self.mark_drag=dict(name=pin,view=i,saved=self.state(),moved=False,start_xy=(e.x,e.y))
                self.mark_hover=pin
                self._redraw_all_marks()
                self.note(f'Moving {pin}   •   Drag along mesh surface (release to update fit)')
                return
            if self.moving or (i and self.buffers[i][3] is not self.project.target):
                self.moving=False;self.draw()
            hit=self.hit(e,i)
            if hit is None:
                # Clicked background outside mesh -> Left-drag orbits!
                self.inspect_drag=[e.x,e.y,i,False];self.orbit_at=(e.x,e.y);return
            f,b=hit;p=self.project;s=p.target if i else p.base
            coords=interp(s.p,s.tri,np.array([f]),b[None,:])[0]
            if not self.pending:
                if not i:
                    side_p=('L' if coords[0]>0 else 'R') if (self.mark_mirror.get() and abs(float(coords[0]))>0.008) else ''
                    self.pending=[self._next_custom_name(side_p),coords.tolist(),True]
                    self.note(f'{self.pending[0]} • Now click the matching location on Donor (Esc to cancel).')
                    self.draw();return
                else:
                    self.note('Click Jason first to place a new custom landmark, or drag any existing pin.');return
            if not i:
                is_new=self.pending[2] if len(self.pending)>2 else False
                name=self.pending[0]
                if is_new and name.startswith('Custom ') and self.mark_mirror.get() and abs(float(coords[0]))>0.008:
                    side_p='L' if coords[0]>0 else 'R'
                    name=self._next_custom_name(side_p)
                    self.pending[0]=name
                self.pending[1]=coords.tolist()
                self.note(f'{name} • Now click the matching location on Donor (Esc to cancel).')
                self.draw();return
            if self.pending[1] is None:self.note('Click Jason first, or drag any existing pin directly.');return
            name,src=self.pending[0],self.pending[1]
            is_new=self.pending[2] if len(self.pending)>2 else False
            self.checkpoint();row=dict(name=name,source=src,target=coords.tolist())
            rows=p.cfg['landmarks'];ind=next((n for n,a in enumerate(rows) if a['name']==name),len(rows));rows[ind:ind+1]=[row]
            added_pair=name
            if is_new and self.mark_mirror.get():
                mname=self._mirror_name(name)
                if mname and not any(a['name']==mname for a in rows):
                    msrc=self._mirror_source(src)
                    mtgt=self._mirror_target(coords)
                    if mtgt is not None:
                        rows.append(dict(name=mname,source=msrc,target=mtgt))
                        added_pair=f'{name} & {mname}'
            self.pending=None;self.refresh_controls();self.landmark.set(name);self.recalc()
            if not is_new and self.advance.get():self.step_point(1)
            else:self.note(f'Added {added_pair} ({len(rows)} total)   •   Click Jason to add another, or drag any pin.')
            return
        if self.moving or (i and self.buffers[i][3] is not self.project.target):
            self.moving=False;self.draw()
        hit=self.hit(e,i)
        if self.tool.get().endswith('brush') and not i:
            if hit is None:
                if not self.xray.get() or not self.buffers or self.buffers[0] is None:return
                face,bary,q,s,fx,fy=self.buffers[0]
                now=np.array([e.x*fx,e.y*fy])
                if not (np.linalg.norm(q[:,:2]-now,axis=1)<self.radius.get()*fx).any():return
            p=self.project
            self.checkpoint();self.drag=True;self.last_dab=None;self.grab_data=None
            if self.tool.get() in ('Sculpt brush','Geometry brush'):
                self.stroke_normals=(p.surface_normals(),p.fit_n.copy())
            elif self.tool.get()=='Texture brush':
                l_idx,layer=self._active_tex_layer()
                self._stroke_layer_idx=l_idx
                self._stroke_mask=p.get_layer_mask(layer).copy()
            self.stroke(e,i);return
        if hit is None:return

    def extract_game_assets(self):
        if prompt_extract_assets(self.root,required=False):
            self.settings=ui.prefs()
            self.note('Extracted fresh Jason & Lucia base assets from GTA VI.')

    def inspect(self,ix):
        g=self.project.base_glb
        if g.doc.get('skins') and 'JOINTS_0' in g.prim['attributes']:
            sk=g.doc['skins'][0]['joints'];weights=[]
            for k in ['0','1']:
                if 'JOINTS_'+k not in g.prim['attributes']:continue
                for j,w in zip(g.attr('JOINTS_'+k)[ix],g.attr('WEIGHTS_'+k)[ix]):
                    if w>0:
                        raw=g.attr('WEIGHTS_'+k)
                        value=float(w)/np.iinfo(raw.dtype).max if np.issubdtype(raw.dtype,np.integer) else float(w)
                        weights.append((value,g.doc['nodes'][sk[j]]['name']))
            text='\n'.join(f'{name}  {w:.1%}' for w,name in sorted(weights,reverse=True))
            self.info.set(f'Vertex {ix}\n\n{text}');self.note(f'Vertex {ix} • '+', '.join(n for _,n in sorted(weights,reverse=True)[:3]))
        else:
            pt=self.project.fit[ix]*1000.0;uv=self.project.base.uv[ix];mk=float(self.project.mask[ix])
            text=f'Pos: {pt[0]:+.1f}, {pt[1]:+.1f}, {pt[2]:+.1f} mm\nUV:  {uv[0]:.4f}, {uv[1]:.4f}\nGeo Mask: {mk:.2f}'
            self.info.set(f'Vertex {ix}\n\n{text}');self.note(f'Vertex {ix} • UV ({uv[0]:.3f}, {uv[1]:.3f}) • Mask {mk:.2f}')

    def cursor_ring(self,e,i):
        if self.tool.get()=='Face Nodes' and self.node_drag is None:
            pin=self._hit_face_node(e.x,e.y) if not i else None
            if pin!=self.node_hover:
                self.node_hover=pin
                self.views[i].configure(cursor='hand2' if pin else '')
                self._redraw_face_nodes_only()
            return
        if self.tool.get()=='Pair landmarks' and self.mark_drag is None:
            pin=self._hit_landmark(e.x,e.y,i) if self.pending is None else None
            if pin!=self.mark_hover:
                self.mark_hover=pin
                self.views[i].configure(cursor='hand2' if pin else 'crosshair')
                self._redraw_all_marks()
            return
        if self.tool.get()=='Align Donor' and self.gizmo_drag is None:
            geom=self.gizmo_geoms[i]
            ax=gz.hit_test(geom,e.x,e.y)
            if ax!=self.gizmo_hover[i]:
                self.gizmo_hover[i]=ax
                self.views[i].configure(cursor='hand2' if ax else '')
                gz.draw_gizmo(self.views[i],geom,hover_axis=ax)
            return
        if i or not self.tool.get().endswith('brush'):return
        self.brush_cursor=(e.x,e.y);self.paint_ring(e.x,e.y)
    def hide_ring(self,e):
        e.widget.delete('brush');self.brush_cursor=None
        if self.tool.get()=='Pair landmarks' and self.mark_drag is None and self.mark_hover is not None:
            self.mark_hover=None;self._redraw_all_marks()
        if self.tool.get()=='Align Donor' and self.gizmo_drag is None:
            for idx,cv in enumerate(self.views):
                if cv is e.widget and self.gizmo_hover[idx] is not None:
                    self.gizmo_hover[idx]=None
                    gz.draw_gizmo(cv,self.gizmo_geoms[idx])
    def paint_ring(self,x,y):
        cv=self.views[0];cv.delete('brush');r=self.radius.get()
        outer='#ffb347' if self.xray.get() else ui.ACCENT
        inner='#d48b2c' if self.xray.get() else '#529c8a'
        for off,color in [(1,'#141e20'),(0,outer)]:
            cv.create_oval(x-r-off,y-r-off,x+r+off,y+r+off,outline=color,tags='brush')
        # Inner falloff guide ring
        inner_ratio={'Soft edge':0.45,'Firm edge':0.72,'Hard edge':0.92}.get(self.falloff.get(),0.5)
        ri=r*inner_ratio
        if ri>=3:
            cv.create_oval(x-ri,y-ri,x+ri,y+ri,outline=inner,dash=(3,3),tags='brush')

    def stroke(self,e,i):
        # Active Sims-style Face Node direct 3D drag
        if self.node_drag is not None:
            nd=self.node_drag
            dx_px=e.x-nd['start_xy'][0]; dy_px=e.y-nd['start_xy'][1]
            if not nd['moved'] and (abs(dx_px)>1 or abs(dy_px)>1):
                nd['moved']=True
            if nd['moved']:
                p=self.project
                state=getattr(e,'state',0)
                shift=bool(state&1)
                ctrl=bool(state&4)
                sc0=nd['start_cfg']
                if ctrl:
                    new_tl=float(np.clip(sc0['tilt']+(dx_px-dy_px)*0.18,-25.0,25.0))
                    p.set_face_node(nd['name'],tilt=new_tl,mirror=self.node_mirror.get())
                    self.node_readout=(e.x,e.y,f"{nd['name']}  Tilt {new_tl:+.1f}°")
                elif shift:
                    new_sc=float(np.clip(sc0['scale']+(dx_px-dy_px)*0.0045,-0.55,0.85))
                    p.set_face_node(nd['name'],scale=new_sc,mirror=self.node_mirror.get())
                    self.node_readout=(e.x,e.y,f"{nd['name']}  Size {new_sc:+.0%}")
                else:
                    d_fit=np.array([dx_px,dy_px,0.0],float) @ nd['scr_to_loc']
                    d_pre=p.inverse_final_xform_delta(d_fit[None,:],weight=np.array([nd['w_xf']]))[0]/nd['eff_s']
                    mv=(np.asarray(sc0['move'],float)+d_pre).clip(-0.045,0.045)
                    p.set_face_node(nd['name'],move=mv.tolist(),mirror=self.node_mirror.get())
                    sign=-1.0 if nd['name'].startswith('R ') else 1.0
                    self.node_readout=(e.x,e.y,f"{nd['name']}  {mv[0]*1000*sign:+.1f}, {mv[1]*1000:+.1f}, {mv[2]*1000:+.1f} mm")
                p.apply_mask_fast();self._bump_geom()
                self.update_eyes()
                self._sync_node_ui()
                self.schedule()
            return
        # Active synced landmark pin drag across mesh surface
        if self.mark_drag is not None:
            md=self.mark_drag
            vi=md['view']
            if not md['moved'] and (abs(e.x-md['start_xy'][0])>2 or abs(e.y-md['start_xy'][1])>2):
                md['moved']=True
            if md['moved']:
                hit=self.hit(e,vi)
                if hit is not None:
                    f,b=hit;s=self.buffers[vi][3]
                    coords=interp(s.p,s.tri,np.array([f]),b[None,:])[0]
                    self._set_landmark_coord(md['name'],vi,coords)
                    self._redraw_all_marks()
            return
        # Active 3D Transform Gizmo drag
        if self.gizmo_drag is not None:
            gd=self.gizmo_drag
            shift=bool(getattr(e,'state',0)&1)
            new_spec,label=gz.apply_drag(
                gd['start_spec'],gd['c_local'],gd['pivot'],gd['geom'],gd['axis'],
                gd['start_xy'],(e.x,e.y),gd['w'],gd['h'],gd['zoom'],self.source_bounds,gd['fx'],gd['fy'],shift=shift
            )
            if self._is_eye_gizmo(gd['target']):
                off=self._eye_offset_cfg()
                es=gd['eye_start']
                if gd['geom']['mode']=='scale':
                    s_new=float(np.clip(np.mean(new_spec['scale']),0.75,1.35))
                    off['scale']=s_new
                    label=f'Eye Size {s_new:.0%}'
                else:
                    # Convert world-space drag delta into Jason's pre-transform local coordinate system
                    s_spec=self.project.cfg['source_psr']
                    rot_s=Rotation.from_euler('xyz',s_spec['rotation'],degrees=True).as_matrix()
                    d_local=(np.asarray(new_spec['position'],float) @ rot_s)/np.asarray(s_spec['scale'],float)
                    d_local=self.project.inverse_final_xform_delta(d_local)
                    if gd['target']=='eyes_both':
                        off['L']=(np.asarray(es['L'],float)+d_local).tolist()
                        off['R']=(np.asarray(es['R'],float)+d_local).tolist()
                    elif gd['target']=='eye_L':
                        off['L']=(np.asarray(es['L'],float)+d_local).tolist()
                        if self.eye_mirror_x.get():
                            off['R']=(np.asarray(es['R'],float)+np.array([-d_local[0],d_local[1],d_local[2]])).tolist()
                    else:
                        off['R']=(np.asarray(es['R'],float)+d_local).tolist()
                        if self.eye_mirror_x.get():
                            off['L']=(np.asarray(es['L'],float)+np.array([-d_local[0],d_local[1],d_local[2]])).tolist()
                self.update_eyes()
                self._sync_eye_sliders()
                self.gizmo_readout=(e.x,e.y,label)
                self._update_psr_readout()
                self.schedule()
                return
            if self._is_head_gizmo(gd['target']):
                hs=gd['head_start']
                s_spec=self.project.cfg['source_psr']
                rot_s=Rotation.from_euler('xyz',s_spec['rotation'],degrees=True).as_matrix()
                scl_s=np.asarray(s_spec['scale'],float)
                mode=gd['geom']['mode']
                if mode=='move':
                    d_local=(np.asarray(new_spec['position'],float) @ rot_s)/scl_s
                    new_pos=(np.asarray(hs['position'],float)+d_local).tolist()
                    new_rot=list(hs['rotation']);new_sc=list(hs['scale'])
                elif mode=='rotate':
                    R0=Rotation.from_euler('xyz',hs['rotation'],degrees=True).as_matrix()
                    R_wn=Rotation.from_euler('xyz',new_spec['rotation'],degrees=True).as_matrix()
                    R_dl=rot_s.T @ (R_wn @ R0.T) @ rot_s
                    new_rot=Rotation.from_matrix(R_dl @ R0).as_euler('xyz',degrees=True).tolist()
                    new_pos=list(hs['position']);new_sc=list(hs['scale'])
                else:
                    new_sc=np.clip(np.asarray(new_spec['scale'],float),0.50,2.00).tolist()
                    new_pos=list(hs['position']);new_rot=list(hs['rotation'])
                self.project.cfg['final_head_xform']={'position':new_pos,'rotation':new_rot,'scale':new_sc}
                self.project.apply_mask_fast();self._bump_geom()
                self.update_eyes()
                self._sync_final_xf_ui()
                self.gizmo_readout=(e.x,e.y,label)
                self._update_psr_readout()
                self.schedule()
                return
            self.project.cfg[gd['target']]=new_spec
            if gd['target']=='target_psr':
                self.donor_proxy_pts=place(self.proxy.p,new_spec)
            self.gizmo_readout=(e.x,e.y,label)
            self._update_psr_readout()
            self.moving=True
            self.schedule()
            return
        # Left-drag orbit in Inspect / Align mode
        if self.inspect_drag is not None:
            sx,sy,vi,moved=self.inspect_drag
            if not moved and (abs(e.x-sx)>3 or abs(e.y-sy)>3):
                self.inspect_drag[3]=True
                moved=True
            if moved:
                self.orbit(e)
            return
        if not self.drag or i:return
        face,bary,q,s,fx,fy=self.buffers[0];depth=self.depths[0]
        x=e.x*fx;y=e.y*fy;radius=self.radius.get()*fx
        now_cv=np.array([float(e.x),float(e.y)])
        now=np.array([x,y])
        if self.grab_data is not None:
            start_cv,initial,influence,mirror,matrix_cv,act=self.grab_data
            delta=np.r_[now_cv-start_cv,0.]@matrix_cv
            shift_act=delta*influence[act,None]+(delta*[-1,1,1])*mirror[act,None]
            w_xf=(self.project.protect*self.project.mask)[act]
            eff_s=np.maximum((self.project.sculpt_guard*self.project.mask)[act],0.02)
            shift_pre=self.project.inverse_final_xform_delta(shift_act,weight=w_xf)/eff_s[:,None]
            self.project.sculpt[:]=initial
            self.project.sculpt[act]+=shift_pre
            self.project.fit=self.project.positions();self.live_shade=True;self.cursor_ring(e,i);self.schedule();return
        if self.last_dab is None:distance=np.linalg.norm(q[:,:2]-now,axis=1)
        else:
            prev=self.last_dab*np.array([fx,fy])
            seg=now-prev;length=np.linalg.norm(seg)
            if length<max(1,radius*.08):return
            along=np.clip(((q[:,:2]-prev)@seg)/(length*length),0,1)
            distance=np.linalg.norm(q[:,:2]-prev-along[:,None]*seg,axis=1)
        self.last_dab=now_cv;on=distance<radius
        pix=np.rint(q[:,:2]).astype(int);xx=pix[:,0].clip(0,face.shape[1]-1);yy=pix[:,1].clip(0,face.shape[0]-1)
        vis=face[yy,xx]
        if self.xray.get():
            reach_mm=self.xray_depth.get()
            if reach_mm<119.5:
                reach=reach_mm/1000.0
                in_r=np.flatnonzero(on)
                if len(in_r):
                    z_max=float(q[in_r,2].max())
                    z_surf=np.where(vis>=0,depth[yy,xx],z_max)
                    on&=(q[:,2]>=z_surf-reach)
        else:
            on&=(vis>=0)&(q[:,2]>=depth[yy,xx]-.0015)
        ids=np.flatnonzero(on);power={'Soft edge':1.4,'Firm edge':.55,'Hard edge':0}[self.falloff.get()]
        if not len(ids):return
        alpha=(1-distance[ids]/radius)**power*self.flow.get()
        p=self.project
        state=getattr(e,'state',0)
        if self.tool.get()=='Sculpt brush' and self.operation.get()=='Grab' and not (state&1):
            w,h=face.shape[1],face.shape[0];bounds=self.source_bounds
            zoom=self.zoom*min(w/.78,h)/min(w,h)
            scale=min(w,h)*.90*zoom/max(bounds[1]-bounds[0])
            view=Rotation.from_euler('yx',self.angles,degrees=True).as_matrix()
            spec=p.cfg['source_psr'];obj=Rotation.from_euler('xyz',spec['rotation'],degrees=True).as_matrix()
            matrix=np.diag([fx,-fy,0.])@view@obj@np.diag(1/np.array(spec['scale']))/scale
            def weld_influence(indices):
                a=np.zeros(len(p.representative),F32);np.maximum.at(a,p.weld[indices],alpha)
                return a[p.weld]*p.sculpt_guard*p.mask
            influence=weld_influence(ids);mirror=np.zeros_like(influence)
            if self.symmetric.get():
                mirror=weld_influence(self.tree.query(s.p[ids]*[-1,1,1])[1])
                total=np.maximum(1.,influence+mirror);influence/=total;mirror/=total
            act=np.flatnonzero((influence>0)|(mirror>0))
            self.grab_data=(now_cv,p.sculpt.copy(),influence,mirror,matrix,act);return
        if self.symmetric.get():
            mir=self.tree.query(s.p[ids]*[-1,1,1])[1];ids=np.r_[ids,mir];alpha=np.r_[alpha,alpha]
        mask=p.mask if self.tool.get()=='Geometry brush' else (self._stroke_mask if self._stroke_mask is not None else p.paint)
        op='Smooth' if state&1 else self.operation.get()
        if state&4:op={'Add':'Subtract','Subtract':'Add','Inflate':'Deflate','Deflate':'Inflate','Topo Fit':'To Base','Conform':'To Base','To Base':'Topo Fit'}.get(op,op)
        if self.tool.get()=='Sculpt brush':
            p.stroke_surface(ids,alpha,op);self.live_shade=True;self.cursor_ring(e,i);self.schedule();return
        # Weld alpha across UV seams so Geometry/Texture mask strokes never split at seams
        welded_alpha=np.zeros(len(p.representative),F32)
        np.maximum.at(welded_alpha,p.weld[ids],alpha)
        a_full=welded_alpha[p.weld]
        sel=a_full>0
        if not sel.any():return
        if op=='Smooth':target=(p.neighbors@mask[p.representative])[p.weld[sel]]
        elif op=='Add':target=1.
        else:target=0.
        a_use=np.minimum(1.,a_full[sel]*3.) if op=='Erase' else a_full[sel]
        mask[sel]=np.clip(mask[sel]+a_use*(target-mask[sel]),0.,1.)
        if self.tool.get()=='Geometry brush':
            p.fit=p.positions();self.live_shade=True
        elif self.tool.get()=='Texture brush' and self.display.get() in ('Lit','Base color') and self.cache is not None:
            if not self._live_tex_timer:
                self._live_tex_timer=self.root.after(70,self._live_tex_blend)
        self.cursor_ring(e,i)
        self.schedule()

    def release(self):
        if self._live_tex_timer:
            self.root.after_cancel(self._live_tex_timer);self._live_tex_timer=None
        if self.node_drag is not None:
            nd=self.node_drag;self.node_drag=None;self.node_readout=None
            if nd['moved']:
                self.undo=(self.undo+[nd['saved']])[-32:];self.redo.clear()
                self.dirty=True;self.title();self.defer_recovery()
                self.project.apply_mask();self._bump_geom();self.update_eyes();self.cache=None
                self._sync_node_ui();self.schedule();self.schedule_material(260)
                self.note(f"Adjusted {nd['name']} (Ctrl+Z to undo)")
            else:
                self._redraw_face_nodes_only()
            return
        if self.mark_drag is not None:
            md=self.mark_drag;self.mark_drag=None
            if md['moved']:
                self.undo=(self.undo+[md['saved']])[-32:];self.redo.clear()
                self.dirty=True;self.title();self.defer_recovery()
                self.recalc()
                self.note(f"Moved landmark {md['name']} (fit updated)")
            else:
                self._redraw_all_marks()
            return
        if self.gizmo_drag is not None:
            gd=self.gizmo_drag
            self.gizmo_drag=None;self.gizmo_readout=None
            self.donor_proxy_pts=None;self.moving=False
            if self.gizmo_saved is not None:
                self.undo=(self.undo+[self.gizmo_saved])[-32:];self.redo.clear()
                self.gizmo_saved=None;self.dirty=True;self.title();self.defer_recovery()
            self._update_psr_readout()
            if self._is_eye_gizmo(gd['target']):
                self.update_eyes();self._sync_eye_sliders();self.schedule()
            elif self._is_head_gizmo(gd['target']):
                self.project.apply_mask();self._bump_geom();self.update_eyes();self._sync_final_xf_ui();self.schedule()
            else:
                self.recalc()
            return
        if self.inspect_drag is not None:
            sx,sy,vi,moved=self.inspect_drag
            self.inspect_drag=None;self.orbit_at=None
            if not moved and vi==0 and self.tool.get()=='Inspect' and self.buffers:
                fake=type('E',(),{'x':sx,'y':sy})()
                hit=self.hit(fake,0)
                if hit is not None:
                    f,b=hit;s=self.project.base
                    ix=s.tri[f][np.argmax([b[0],b[1],1-b.sum()])]
                    self.inspect(ix)
            return
        if self.drag:
            self.drag=None;self.grab_data=None;self.live_shade=False
            if self.tool.get() in ('Geometry brush','Sculpt brush'):
                self.project.apply_mask();self._bump_geom();self.update_eyes();self.cache=None
                self.schedule()
                self.schedule_material(450)
            else:
                if self._stroke_mask is not None:
                    layers=self.project.cfg.get('layers',[])
                    layer=layers[self._stroke_layer_idx] if (self._stroke_layer_idx is not None and 0<=self._stroke_layer_idx<len(layers)) else None
                    self.project.set_layer_mask(layer,self._stroke_mask)
                    self._stroke_mask=None;self._stroke_layer_idx=None
                    self.refresh_controls()
                self.refresh_material()

    def strength(self):
        val=simpledialog.askfloat('Geometry blend','Global morph strength (0–1)',minvalue=0,maxvalue=1,initialvalue=self.project.cfg['strength'])
        if val is not None:
            self.checkpoint();self.project.cfg['strength']=val
            self.strength_var.set(val);self.strength_lbl.set(f'{val:.0%}')
            self.recalc()

    def transform(self,key):
        spec=self.project.cfg[key]
        win=tk.Toplevel(self.root);win.title('Template transform' if key=='source_psr' else 'Donor transform')
        win.transient(self.root);win.configure(background=ui.PANEL)
        fields={}
        for axis,lbl in enumerate(['X','Y','Z']):
            ttk.Label(win,text=lbl,foreground=ui.ACCENT,font=('Segoe UI',9,'bold')).grid(row=0,column=axis+1,pady=(6,2))
        for r,k in enumerate(['position','rotation','scale'],start=1):
            ttk.Label(win,text=k.title()+(' (°)' if k=='rotation' else '')).grid(row=r,column=0,padx=10,pady=5,sticky='w')
            fields[k]=[]
            for axis in range(3):
                v=tk.StringVar(value=f'{spec[k][axis]:.5g}');fields[k].append(v)
                ttk.Entry(win,width=13,textvariable=v).grid(row=r,column=axis+1,padx=3,pady=3)
        def reset():
            defaults={'position':[0,0,0],'rotation':[0,0,0],'scale':[1,1,1]}
            for k,vals in defaults.items():
                for v,val in zip(fields[k],vals):v.set(str(val))
        def apply():
            new={k:[float(v.get()) for v in vs] for k,vs in fields.items()}
            if not np.isfinite(list(new.values())).all() or min(new['scale'])<=0:
                raise ValueError('Enter finite values and positive scales')
            self.checkpoint();self.project.cfg[key]=new;win.destroy();self.recalc()
        btns=ttk.Frame(win);btns.grid(row=4,column=0,columnspan=4,sticky='e',padx=10,pady=10)
        ttk.Button(btns,text='Reset identity',command=reset,style='Small.TButton').pack(side='left',padx=4)
        ttk.Button(btns,text='Cancel',command=win.destroy,style='Small.TButton').pack(side='left',padx=4)
        ttk.Button(btns,text='Apply',command=apply,style='Accent.TButton').pack(side='left',padx=4)

    def layer_index(self):
        if not self.list.curselection():return None
        return len(self.project.cfg['layers'])-1-self.list.curselection()[0]
    def layer_update(self,ix):
        self.refresh_controls();self.list.selection_clear(0,'end')
        if ix is not None and ix>=0:self.list.selection_set(len(self.project.cfg['layers'])-1-ix)
        elif self.list.size():self.list.selection_set(0)
        self._sync_tex_layer_combo()
        self._sync_final_xf_ui()
        self._sync_teeth_ui()
        self.refresh_material()
    def move(self,step):
        ix=self.layer_index();layers=self.project.cfg['layers']
        if ix is not None and 0<=ix+step<len(layers):
            self.checkpoint();layers[ix],layers[ix+step]=layers[ix+step],layers[ix];self.layer_update(ix+step)
    def toggle(self):
        ix=self.layer_index()
        if ix is not None:
            self.checkpoint();l=self.project.cfg['layers'][ix];l['enabled']=not l.get('enabled',True);self.layer_update(ix)
    def delete_layer(self):
        ix=self.layer_index()
        if ix is not None:self.checkpoint();del self.project.cfg['layers'][ix];self.layer_update(None)
    def add_layer(self):
        kind=self.kind.get().lower();l=dict(kind=kind,name=self.kind.get(),opacity=1.,enabled=True)
        if kind=='donor color':
            l.update(kind='transfer',name='Donor color')
        elif kind.endswith('image'):
            f=filedialog.askopenfilename(filetypes=[('Image','*.png *.tif *.tiff *.jpg *.jpeg')])
            if not f:return
            l.update(file=relative(f,self.project.path.parent),name=Path(f).stem)
        elif kind=='hsl':l.update(hue=0.,saturation=1.,lightness=0.)
        elif kind=='levels':l.update(black=0.,white=255.,gamma=1.)
        else:l['points']=[[0,0],[128,128],[255,255]]
        self.checkpoint();layers=self.project.cfg['layers'];layers.append(l);self.layer_update(len(layers)-1)

    def edit_layer(self):
        ix=self.layer_index()
        if ix is None:return
        layer=self.project.cfg['layers'][ix]
        win=tk.Toplevel(self.root);win.title(f"Edit layer — {layer['name']}")
        win.transient(self.root);win.configure(background=ui.PANEL)
        frm=ttk.Frame(win,padding=12);frm.pack(fill='both',expand=True)
        slider_specs={
            'opacity':(0.0,1.0),'hue':(-180.0,180.0),'saturation':(0.0,2.5),'lightness':(-0.5,0.5),
            'black':(0.0,254.0),'white':(1.0,255.0),'gamma':(0.1,4.0)
        }
        fields={}
        row=0
        for key in [k for k in ['name','opacity','hue','saturation','lightness','black','white','gamma','points'] if k in layer]:
            ttk.Label(frm,text=key.title()).grid(row=row,column=0,padx=(0,10),pady=4,sticky='w')
            if key in slider_specs:
                lo,hi=slider_specs[key]
                v=tk.DoubleVar(value=float(layer[key]));fields[key]=v
                lbl=tk.StringVar(value=f'{v.get():.2f}')
                v.trace_add('write',lambda *_,v=v,lbl=lbl:lbl.set(f'{v.get():.2f}'))
                ttk.Scale(frm,from_=lo,to=hi,variable=v,length=190).grid(row=row,column=1,padx=4,sticky='ew')
                ttk.Label(frm,textvariable=lbl,foreground=ui.ACCENT,width=7).grid(row=row,column=2,sticky='e')
            else:
                v=tk.StringVar(value=json.dumps(layer[key]) if key=='points' else str(layer[key]))
                fields[key]=v
                ttk.Entry(frm,textvariable=v,width=30).grid(row=row,column=1,columnspan=2,padx=4,sticky='ew')
            row+=1
        def apply():
            values={k:(v.get() if k=='name' else json.loads(v.get()) if k=='points' else float(v.get())) for k,v in fields.items()}
            if not 0<=values['opacity']<=1:raise ValueError('Opacity must be between 0 and 1')
            if 'points' in values:
                ar=np.asarray(values['points'],float)
                if ar.ndim!=2 or ar.shape[1]!=2 or len(ar)<2 or np.any(np.diff(ar[:,0])<=0):
                    raise ValueError('Use ordered [input, output] curve points')
            self.checkpoint();layer.update(values);win.destroy();self.layer_update(ix)
        btns=ttk.Frame(frm);btns.grid(row=row,column=0,columnspan=3,sticky='e',pady=(10,0))
        ttk.Button(btns,text='Cancel',command=win.destroy,style='Small.TButton').pack(side='left',padx=4)
        ttk.Button(btns,text='Apply',command=apply,style='Accent.TButton').pack(side='left',padx=4)

    def export_layer(self):
        if not self.material_ready(self.export_layer):return
        ix=self.layer_index()
        if ix is None:return
        l=self.project.cfg['layers'][ix]
        if l['kind']=='transfer':im=Image.fromarray(self.cache[0])
        elif l.get('file'):im=Image.open(self.project.path.parent/l['file']).copy()
        else:self.note('Select an image or donor transfer layer to export pixels.');return
        dest=filedialog.asksaveasfilename(defaultextension='.png',initialfile=l['name']+'.png')
        if dest:im.save(dest)
    def map_out(self,slot):
        if not self.material_ready(lambda:self.map_out(slot)):return
        dest=filedialog.asksaveasfilename(defaultextension='.png',initialfile=['BaseColor.png','Normal.png'][slot])
        if dest:Image.fromarray([self.color,self.normal][slot]).save(dest)


def prompt_extract_assets(root, required=True):
    """Modal setup dialog that extracts Jason & Lucia base assets from the user's GTA VI Game folder."""
    prefs=ui.prefs()
    win=tk.Toplevel(root)
    win.title('Jasonifier — GTA VI Base Asset Setup')
    win.configure(bg=ui.BG)
    win.resizable(False,False)
    win.transient(root)
    win.grab_set()
    result={'ok':False}

    frm=ttk.Frame(win,padding=18);frm.pack(fill='both',expand=True)
    ttk.Label(frm,text='Extract Base Assets from GTA VI',style='Title.TLabel').pack(anchor='w',pady=(0,6))
    desc=(
        'Jasonifier does not ship any GTA VI game files.\n'
        'Select your GTA VI "Game" folder (the folder containing packs.rpf) to extract\n'
        'Jason & Lucia\'s stock head, eye, and teeth base assets locally (~2 seconds).'
    )
    ttk.Label(frm,text=desc,style='Muted.TLabel',justify='left').pack(anchor='w',pady=(0,12))

    row=ttk.Frame(frm);row.pack(fill='x',pady=(0,10))
    ttk.Label(row,text='GTA VI Game folder:').pack(anchor='w',pady=(0,4))
    g_var=tk.StringVar(value=prefs.get('game_dir',''))
    prow=ttk.Frame(row);prow.pack(fill='x')
    ent=ttk.Entry(prow,textvariable=g_var,width=56);ent.pack(side='left',fill='x',expand=True,padx=(0,6))
    def browse():
        d=filedialog.askdirectory(parent=win,title='Select GTA VI "Game" folder (containing packs.rpf)',initialdir=g_var.get() or None)
        if d:g_var.set(d)
    ttk.Button(prow,text='Browse…',command=browse,style='Small.TButton').pack(side='left')

    status_var=tk.StringVar(value='Ready. Select your Game folder and click Extract.')
    ttk.Label(frm,textvariable=status_var,style='Muted.TLabel').pack(anchor='w',pady=(4,4))
    pbar=ttk.Progressbar(frm,mode='determinate',maximum=10,length=440)
    pbar.pack(fill='x',pady=(0,12))

    btns=ttk.Frame(frm);btns.pack(fill='x')
    btn_cancel=ttk.Button(btns,text='Quit' if required else 'Cancel',command=win.destroy,style='Small.TButton')
    btn_cancel.pack(side='right',padx=(6,0))
    btn_go=ttk.Button(btns,text='Extract Base Assets',style='Active.TButton')
    btn_go.pack(side='right')

    def run_extract():
        gd=g_var.get().strip()
        if not gd:
            messagebox.showwarning('Jasonifier','Please select your GTA VI "Game" folder first.',parent=win)
            return
        btn_go.config(state='disabled');btn_cancel.config(state='disabled')
        try:
            def prog(step,total,msg):
                pbar.config(maximum=total,value=step)
                status_var.set(msg)
                win.update_idletasks()
            ae.extract_base_assets(gd,progress=prog)
            prefs['game_dir']=gd;ui.put_prefs(prefs)
            result['ok']=True
            win.destroy()
        except Exception as exc:
            btn_go.config(state='normal');btn_cancel.config(state='normal')
            status_var.set(f'Error: {exc}')
            messagebox.showerror('Asset Extraction Failed',str(exc),parent=win)

    btn_go.config(command=run_extract)
    win.update_idletasks()
    sw,sh=win.winfo_screenwidth(),win.winfo_screenheight()
    ww,wh=win.winfo_reqwidth(),win.winfo_reqheight()
    win.geometry(f'+{(sw-ww)//2}+{(sh-wh)//2}')
    root.wait_window(win)
    return result['ok']


def main():
    if '--check' in sys.argv:
        import numpy, scipy, PIL, deflate
        if ae.has_base_assets():
            p=Project(JASON_TEMPLATE)
            print(f'Jasonifier self-check OK ({p.character_label}, {len(p.fit)} verts)')
        else:
            assert (ROOT/'templates/template_jason.jsnf').is_file()
            assert (ROOT/'templates/template_lucia.lsnf').is_file()
            assert (ROOT/'templates/mr1_order.bin').is_file()
            assert (ROOT/'templates/fr1_order.bin').is_file()
            print('Jasonifier self-check OK (ready for first-run GTA VI asset extraction)')
        return
    if '--extract' in sys.argv:
        ix=sys.argv.index('--extract')
        if ix+1>=len(sys.argv):
            raise SystemExit('Usage: python editor.py --extract "<path-to-GTA-VI-Game-folder>"')
        ae.extract_base_assets(sys.argv[ix+1],progress=lambda s,t,m:print(f'[{s}/{t}] {m}'))
        return
    root=tk.Tk()
    ui.style(root)
    def error(exc,value,trace):
        import traceback
        traceback.print_exception(exc,value,trace)
        messagebox.showerror('Jasonifier',str(value),parent=root)
    root.report_callback_exception=error
    if not ae.has_base_assets():
        root.withdraw()
        ok=prompt_extract_assets(root,required=True)
        if not ok or not ae.has_base_assets():
            root.destroy()
            return
        root.deiconify()
    recent=ui.prefs().get('recent',[])
    candidates=[]
    if len(sys.argv)>1:
        candidates.append(Path(sys.argv[1]))
    candidates.extend(Path(p) for p in recent if Path(p).is_file())
    for fb in (JASON_TEMPLATE,LUCIA_TEMPLATE):
        if fb.is_file():
            candidates.append(fb)
    editor=None;last_exc=None
    for cand in candidates:
        try:
            editor=Editor(root,cand)
            break
        except Exception as exc:
            last_exc=exc
    if editor is None:
        messagebox.showerror('Jasonifier',str(last_exc or 'No project or template found'))
        raise last_exc or RuntimeError('No project or template found')
    root.after(150,editor.offer_recovery)
    root.mainloop()


if __name__=='__main__':main()
