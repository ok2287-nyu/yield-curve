"""Export genuine model traces on independent synthetic traffic; no rounD input.

Run from repo root. Only use trusted checkpoints approved by their owners.
The synthetic environment is NOT ReplayEnv and does not reproduce the benchmark.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roundabout_wm.config import Config
from roundabout_wm.controller.imagine import ego_paths, imagine
from roundabout_wm.controller.planner import ModelPlanner
from roundabout_wm.controller.replay import collisions
from roundabout_wm.kinematics import step_np
from roundabout_wm.models.world_model import WorldModel, WMConfig
from roundabout_wm.render import render_frame
from roundabout_wm import render

SCENES = {
    'following': (7., 0., [(14., 4.)]),
    'bend': (6., .035, [(16., 4.)]),
    'clear': (6., 0., []),
    'crossing': (5., 0., []),
}
ACC = {'brake': -3., 'coast': 0., 'go': 1.5}
CFG = Config()
DT = CFG.data.dt


def along(s, k):
    if k:
        return np.array([np.sin(k*s)/k, (1-np.cos(k*s))/k, k*s])
    return np.array([s, 0., 0.])


def vehicle(pose):
    return dict(x=float(pose[0]), y=float(pose[1]), heading=float(pose[2]), length=4.5, width=1.9)


class Scene:
    def __init__(self, name):
        self.name = name
        self.speed, self.k, self.actors = SCENES[name]
        self.index = list(SCENES).index(name)

    def others(self, t):
        cars = [vehicle(along(s+v*t, self.k)) for s, v in self.actors]
        if self.name == 'crossing':
            cars.append(vehicle([13., -13.+5.*t, np.pi/2]))
        return {**{key: np.asarray([car[key] for car in cars], dtype=float)
                   for key in ('x','y','heading','length','width')},
                'trackId': np.arange(len(cars))}

    def crop(self, x, y, heading, rc):
        """Independent analytic grayscale road mask, not a recorded background."""
        r,c = np.indices((rc.size,rc.size))
        f,l = (rc.ego_row-r)*rc.m_per_px,(rc.ego_col-c)*rc.m_per_px
        xx=x+f*np.cos(heading)-l*np.sin(heading)
        yy=y+f*np.sin(heading)+l*np.cos(heading)
        d = np.abs(np.hypot(xx, yy-1/self.k)-1/self.k) if self.k else np.abs(yy)
        if self.name == 'crossing':
            d=np.minimum(d,np.abs(xx-13.))
        return np.where(d<.08, 170, np.where(d<3.75, 100, 25)).astype(np.uint8)

    def frame(self, state, t):
        return render_frame(vehicle(state), self.others(t), self, CFG.render)

    def initial(self, stats):
        times = np.arange(1-CFG.data.n_cond, 1)*DT
        frames = np.stack([self.frame(np.r_[along(self.speed*t, self.k), self.speed], t) for t in times])
        a = (np.array([0.,self.k])-stats['action_mean'])/stats['action_std']
        v = (self.speed-stats['speed_mean'])/stats['speed_std']
        return {'images':torch.tensor(frames,dtype=torch.float32)/255.,
                'actions':torch.tensor(np.tile(a,(CFG.data.n_cond-1,1)),dtype=torch.float32),
                'speed':torch.full((CFG.data.n_cond,1),float(v),dtype=torch.float32)}


def png(frame):
    # Display road as gray-green, decoded occupancy in mint and fixed ego in blue.
    road,other,ego = frame.astype(np.float32)/255.
    rgb = np.array([18,35,32])+road[...,None]*np.array([45,54,50])
    rgb = rgb*(1-other[...,None])+other[...,None]*np.array([140,219,173])
    rgb = rgb*(1-ego[...,None])+ego[...,None]*np.array([107,168,250])
    buf=io.BytesIO(); Image.fromarray(np.rint(rgb).clip(0,255).astype(np.uint8)).save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')


def record(frame,state,**extra):
    return dict(png=png(frame),speed=float(state[3]),**extra)


def planner(model,stats,scene):
    p=ModelPlanner(model,stats,CFG,seed=0)
    # Minimal synthetic adapter for the actual ModelPlanner.reset contract.
    env=SimpleNamespace(item=scene.initial(stats),window=scene.index,
                        path=SimpleNamespace(route_table=lambda *_: (np.array([0.,200.]),np.array([scene.k,scene.k]))))
    p.reset(env)
    return p,env


@torch.no_grad()
def forecast(model,stats,scene,action):
    p,_=planner(model,stats,scene)
    state=np.r_[along(0.,scene.k),scene.speed]
    start=scene.frame(state,0.)
    h,prev=p.warm()
    paths=ego_paths(state,p.route_s,p.route_k,np.full((1,20),ACC[action]),CFG)
    # One prior sample, no dropout: a sampled visual forecast, not the action-gain diagnostic.
    out=imagine(model,h,paths,stats,CFG,n_samples=1,n_masks=1,seed=0,prev0=prev)
    greens=out['green'][0,0,0].detach().cpu().numpy()
    frames=[record(start,state)]
    for i,(s,g) in enumerate(zip(paths['state'][0,1:],greens),1):
        f=scene.frame(s,i*DT)
        f[1]=np.rint(g.clip(0,1)*255).astype(np.uint8)
        frames.append(record(f,s))
    return frames


@torch.no_grad()
def drive(model,stats,scene):
    p,env=planner(model,stats,scene)
    p.record_trace=True
    s=np.r_[along(0.,scene.k),scene.speed]
    f=scene.frame(s,0.)
    frames=[record(f,s,collision=None,pick=None)]
    travelled=0.; action=np.array([0.,scene.k]);
    for i in range(30):
        obs=dict(t=i,state=s,image=f,action=action,s=travelled)
        # The original planner samples 4 priors x 4 masks and chooses among six plans.
        torch.manual_seed(i+1000*scene.index)
        a=p.act(env,obs)
        k=scene.k if s[3]>=CFG.data.v_min_curvature else 0.
        action=np.array([a,k]); new=step_np(s,action,DT)
        travelled+=.5*(s[3]+new[3])*DT; s=new
        f=scene.frame(s,(i+1)*DT)
        hits=collisions(vehicle(s),scene.others((i+1)*DT))
        frames.append(record(f,s,collision='/'.join(sorted({h[1] for h in hits})) or None,pick=p.trace[-1]['pick']))
        if hits: break
    return frames


def load(path,device):
    # torch.load may deserialize Python objects; the caller must trust these files.
    ckpt=torch.load(path,map_location=device,weights_only=False)
    model=WorldModel(WMConfig(**ckpt['wm_cfg'])).to(device)
    model.load_state_dict(ckpt['model'],strict=True); model.eval()
    stats=ckpt['stats']; step=int(ckpt['step'])
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    return model,stats,step,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anchor',type=Path,required=True); p.add_argument('--v4',type=Path,required=True)
    p.add_argument('--encoder',choices=('cnn','vit','mae-vit'),required=True)
    p.add_argument('--scenes',nargs='+',choices=list(SCENES),default=list(SCENES))
    p.add_argument('--mode',choices=('forecast','drive','both'),default='both')
    p.add_argument('--device',default='cpu');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--approved-checkpoints',action='store_true',help='confirm team approved usage and checkpoint files are trusted')
    a=p.parse_args()
    if not a.approved_checkpoints: p.error('Confirm team approval and trusted checkpoints with --approved-checkpoints')
    if a.anchor.resolve()==a.v4.resolve(): p.error('Anchor and v4 must be distinct checkpoint files')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    torch.set_num_threads(min(8,torch.get_num_threads()))
    models={key:load(path,a.device) for key,path in [('anchor',a.anchor),('v4',a.v4)]}
    if models['anchor'][3]==models['v4'][3]: p.error('Anchor and v4 checkpoint contents are identical')
    expected_encoder = 'cnn' if a.encoder == 'cnn' else 'vit'
    if any(m[0].cfg.encoder != expected_encoder for m in models.values()): p.error('Model encoder mismatch (MAE and scratch both use the ViT architecture; verify pretraining provenance manually)')
    for name in a.scenes:
        scene=Scene(name)
        choices=[('forecast',act) for act in ACC] if a.mode!='drive' else []
        if a.mode!='forecast': choices.append(('drive','scripted'))
        for mode,key in choices:
            data=dict(schema=1,source='independent-synthetic',kind=mode,scene=name,encoder=a.encoder,dt=DT,seed=0,revision=revision,
                      rasterizer='opencv' if render.cv2 is not None else 'pillow-synthetic-fallback')
            data['action' if mode=='forecast' else 'referee']=key
            for recipe,(model,stats,step,sha) in models.items():
                frames=forecast(model,stats,scene,key) if mode=='forecast' else drive(model,stats,scene)
                data[recipe]=dict(step=step,checkpoint_sha256=sha,frames=frames)
            path=a.out/name/a.encoder/f'{mode}-{key}.json'; path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')),encoding='utf-8');temp.replace(path)
            print(path,flush=True)

if __name__=='__main__': main()
