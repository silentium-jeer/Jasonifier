import ctypes
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np

from mesh import ROOT

BG='#121519'
PANEL='#1b1f25'
FIELD='#14171c'
EDGE='#2c333c'
TEXT='#e6ebf0'
MUTED='#95a2b0'
ACCENT='#5ce0bf'
PREFS=ROOT/'work'/'editor-settings.json'


def dark_titlebar(win):
    if sys.platform!='win32':return
    try:
        win.update_idletasks()
        hwnd=ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
        val=ctypes.c_int(1)
        for attr in (20,19):
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd,attr,ctypes.byref(val),ctypes.sizeof(val))==0:
                break
    except Exception:
        pass


def style(root):
    root.configure(background=BG)
    root.option_add('*Font',('Segoe UI',10))
    root.option_add('*TCombobox*Listbox.background',FIELD)
    root.option_add('*TCombobox*Listbox.foreground',TEXT)
    root.option_add('*TCombobox*Listbox.selectBackground','#29594c')
    st=ttk.Style(root);st.theme_use('clam')
    st.configure('.',background=PANEL,foreground=TEXT,fieldbackground=FIELD,bordercolor=EDGE,
                 lightcolor=PANEL,darkcolor=PANEL,troughcolor=FIELD,selectbackground='#29594c',
                 selectforeground='white',font=('Segoe UI',10))
    st.configure('TFrame',background=PANEL)
    st.configure('Viewport.TFrame',background=BG)
    st.configure('Header.TFrame',background='#171b20')
    st.configure('Header.TLabel',background='#171b20',foreground=TEXT,font=('Segoe UI Semibold',10))
    st.configure('TButton',padding=(9,5),background='#272d35',foreground=TEXT,relief='flat',borderwidth=1,bordercolor=EDGE)
    st.map('TButton',background=[('pressed','#38414d'),('active','#323a45')])
    st.configure('Small.TButton',padding=(6,4),width=0,background='#242a32',foreground=TEXT,relief='flat',borderwidth=1,bordercolor=EDGE,font=('Segoe UI',9))
    st.map('Small.TButton',background=[('pressed','#38414d'),('active','#303843')])
    st.configure('Active.TButton',padding=(6,4),width=0,background='#205447',foreground='#ecfff9',relief='flat',borderwidth=1,bordercolor=ACCENT,font=('Segoe UI',9,'bold'))
    st.map('Active.TButton',background=[('pressed','#296959'),('active','#266354')])
    st.configure('Accent.TButton',background=ACCENT,foreground='#0d231d',bordercolor=ACCENT,font=('Segoe UI',10,'bold'))
    st.map('Accent.TButton',background=[('pressed','#43c2a2'),('active','#7eedd0')])
    st.configure('TNotebook',background=PANEL,tabmargins=(0,0,0,4),borderwidth=0)
    st.configure('TNotebook.Tab',padding=(14,7),background=FIELD,foreground=MUTED,borderwidth=0)
    st.map('TNotebook.Tab',background=[('selected',PANEL)],foreground=[('selected',ACCENT)])
    st.configure('TCombobox',padding=4,arrowcolor=MUTED,bordercolor=EDGE,lightcolor=FIELD,darkcolor=FIELD)
    st.map('TCombobox',fieldbackground=[('readonly',FIELD)],foreground=[('readonly',TEXT)])
    st.configure('Muted.TLabel',foreground=MUTED)
    st.configure('Section.TLabel',font=('Segoe UI',10,'bold'),foreground=TEXT)
    st.configure('TCheckbutton',indicatorbackground=FIELD,indicatorforeground=ACCENT)
    st.map('TCheckbutton',background=[('active',PANEL)])
    st.configure('TScale',background='#4f616a',troughcolor='#121519',bordercolor=EDGE,lightcolor='#4f616a',darkcolor='#4f616a')
    st.configure('Vertical.TScrollbar',background='#2c333c',troughcolor=PANEL,bordercolor=PANEL,arrowcolor=MUTED,gripcount=0)
    st.map('Vertical.TScrollbar',background=[('active','#3d4754')])
    st.configure('TPanedwindow',background=BG,sashwidth=5)
    st.configure('TSeparator',background=EDGE)
    root.option_add('*Menu.background',PANEL);root.option_add('*Menu.foreground',TEXT)
    root.option_add('*Menu.activeBackground','#29594c');root.option_add('*Menu.activeForeground','white')
    root.after(10,lambda:dark_titlebar(root))


def prefs():
    try:return json.loads(PREFS.read_text('utf-8'))
    except (OSError,ValueError):return {}


def put_prefs(data):
    PREFS.parent.mkdir(parents=True,exist_ok=True)
    tmp=PREFS.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2),'utf-8');tmp.replace(PREFS)


class ScrollingTab(ttk.Frame):
    def __init__(self,parent):
        super().__init__(parent)
        self.canvas=tk.Canvas(self,highlightthickness=0,bg=PANEL,width=292)
        self.sb=ttk.Scrollbar(self,orient='vertical',command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.sb.set)
        self.sb.pack(side='right',fill='y');self.canvas.pack(side='left',fill='both',expand=True)
        self.content=ttk.Frame(self.canvas,padding=(10,4,10,12))
        self.win=self.canvas.create_window(0,0,anchor='nw',window=self.content)
        self.canvas.bind('<Configure>',self._on_canvas_configure)
        self.content.bind('<Configure>',lambda _:self.refresh(False))
        self.wheel_tag=f'InspectorWheel{id(self)}'
        self.canvas.bind_class(self.wheel_tag,'<MouseWheel>',self.wheel)
    def _on_canvas_configure(self,e):
        self.canvas.itemconfigure(self.win,width=max(1,e.width))
        self.refresh(False)
    def refresh(self,reset_scroll=False):
        cw=max(1,self.canvas.winfo_width())
        ch=max(1,self.canvas.winfo_height())
        if cw>1:self.canvas.itemconfigure(self.win,width=cw)
        req_h=max(self.content.winfo_reqheight(),ch)
        self.canvas.configure(scrollregion=(0,0,cw,req_h))
        if reset_scroll or self.content.winfo_reqheight()<=ch:
            self.canvas.yview_moveto(0.0)
    def wheel(self,e):
        if isinstance(e.widget,(ttk.Combobox,tk.Listbox)):return
        if self.content.winfo_reqheight()<=self.canvas.winfo_height():return 'break'
        self.canvas.yview_scroll(-int(e.delta/120)*3,'units')
        return 'break'
    def attach(self):
        def add(w):
            if isinstance(w,(ttk.Combobox,tk.Listbox)):return
            tags=w.bindtags()
            if self.wheel_tag not in tags:
                w.bindtags((self.wheel_tag,)+tags)
            for c in w.winfo_children():add(c)
        add(self.content)


def proxy(surface):
    if len(surface.tri)<120000:return surface
    # Weld only for navigation. Keep the original triangle numbers for every editing pick.
    import copy
    pitch=np.ptp(surface.p,axis=0).max()/100
    cell=np.floor((surface.p-surface.p.min(0))/pitch).astype(np.int32)
    # Distinct texture charts need separate representatives at atlas boundaries.
    uv=np.floor(surface.uv*24).astype(np.int32)
    key=cell[:,0].astype(np.int64)
    for column,base in [(cell[:,1],128),(cell[:,2],128),(uv[:,0],32),(uv[:,1],32)]:
        key=key*base+column
    _,ix,inv=np.unique(key,return_index=True,return_inverse=True)
    tris=inv[surface.tri];ok=(tris[:,0]!=tris[:,1])&(tris[:,1]!=tris[:,2])&(tris[:,2]!=tris[:,0])
    out=copy.copy(surface);out.tri=np.ascontiguousarray(tris[ok],np.int32)
    out.p=surface.p[ix];out.n=surface.n[ix];out.uv=surface.uv[ix];out.source_indices=ix
    return out
