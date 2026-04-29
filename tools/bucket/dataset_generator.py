import argparse, json, os
from pathlib import Path
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np


def rot_matrix(yaw, pitch, roll):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    return Rz @ Ry @ Rx

def make_sample(num_points, rng):
    L,W,H = rng.uniform(3,6), rng.uniform(1.6,2.6), rng.uniform(1,2)
    yaw,pitch,roll = np.deg2rad(rng.uniform(-30,30)), np.deg2rad(rng.uniform(-5,5)), np.deg2rad(rng.uniform(-5,5))
    noise = rng.uniform(0.005,0.04); out_ratio=rng.uniform(0.01,0.1)
    face_ratios = rng.dirichlet(np.ones(5)); counts = np.maximum((face_ratios*num_points*(1-out_ratio)).astype(int), 64)
    def sample_face(fid, n):
        u,v = rng.random(n), rng.random(n)
        if fid==0: p=np.c_[(u-0.5)*L, (v-0.5)*W, np.zeros(n)]
        elif fid==1: p=np.c_[(u-0.5)*L, -W/2*np.ones(n), v*H]
        elif fid==2: p=np.c_[(u-0.5)*L, W/2*np.ones(n), v*H]
        elif fid==3: p=np.c_[L/2*np.ones(n), (u-0.5)*W, v*H]
        else: p=np.c_[-L/2*np.ones(n), (u-0.5)*W, v*H]
        return p
    pts=[]; lbs=[]
    for i,c in enumerate(counts):
        p=sample_face(i,c)
        if i in [1,2]: p[:,1]+=0.02*np.sin(3*p[:,0]/max(L,1e-6))*rng.uniform(-1,1)
        pts.append(p); lbs.append(np.full(c,i))
    p=np.concatenate(pts); y=np.concatenate(lbs)
    # occlusion/missing
    keep = rng.random(p.shape[0]) > rng.uniform(0.02,0.15)
    p,y=p[keep],y[keep]
    # outliers
    no=int(num_points*out_ratio)
    out=rng.uniform(low=[-L,-W,-0.3], high=[L,W,H+0.5], size=(no,3))
    p=np.concatenate([p,out]); y=np.concatenate([y,np.full(no,5)])
    R=rot_matrix(yaw,pitch,roll); p=(p@R.T)+rng.normal(0,noise,p.shape)
    if p.shape[0]>=num_points: idx=rng.choice(p.shape[0],num_points,replace=False)
    else: idx=np.concatenate([np.arange(p.shape[0]),rng.choice(p.shape[0],num_points-p.shape[0],replace=True)])
    p,y=p[idx],y[idx]
    z=(p[:,2]-p[:,2].min())/(np.ptp(p[:,2])+1e-6); cxy=p[:,:2].mean(0,keepdims=True); rho=np.linalg.norm(p[:,:2]-cxy,axis=1)
    density=1.0/(np.sort(np.linalg.norm(p[:,None,:]-p[None,:,:],axis=-1),axis=1)[:,1:9].mean(1)+1e-6)
    feat=np.c_[z,rho,density].astype(np.float32)
    boundary=((np.abs(np.abs(p[:,0])-L/2)<0.05)|(np.abs(np.abs(p[:,1])-W/2)<0.05)|(np.abs(p[:,2])<0.05)).astype(np.int64)
    meta=dict(length=float(L),width=float(W),height=float(H),yaw=float(np.rad2deg(yaw)),pitch=float(np.rad2deg(pitch)),roll=float(np.rad2deg(roll)),
        noise_level=float(noise),outlier_ratio=float(out_ratio),occlusion_ratio=float(1-keep.mean()),missing_ratio=float(rng.uniform(0.01,0.1)),num_points=int(num_points))
    return p.astype(np.float32), y.astype(np.int64), feat, boundary, meta

def main():
    ap=argparse.ArgumentParser();
    ap.add_argument('--out_dir',default='data/bucket_sim'); ap.add_argument('--num_train',type=int,default=1000); ap.add_argument('--num_val',type=int,default=200); ap.add_argument('--num_test',type=int,default=200); ap.add_argument('--num_points',type=int,default=8192); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--save_features',action='store_true'); ap.add_argument('--save_boundary',action='store_true')
    args=ap.parse_args(); rng=np.random.default_rng(args.seed)
    for split,num in [('train',args.num_train),('val',args.num_val),('test',args.num_test)]:
        pp=Path(args.out_dir)/split/'points'; mp=Path(args.out_dir)/split/'meta'; pp.mkdir(parents=True,exist_ok=True); mp.mkdir(parents=True,exist_ok=True)
        for i in range(1,num+1):
            pts,lbs,feat,bnd,meta=make_sample(args.num_points,rng); meta['seed']=int(args.seed+i)
            kw={'points':pts,'labels':lbs}
            if args.save_features: kw['features']=feat
            if args.save_boundary: kw['boundary']=bnd
            np.savez(pp/f'{i:06d}.npz',**kw)
            with open(mp/f'{i:06d}.json','w') as f: json.dump(meta,f,indent=2)
    print('done')
if __name__=='__main__': main()
