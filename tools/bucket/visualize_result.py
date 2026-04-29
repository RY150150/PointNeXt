import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import argparse, os, numpy as np
COLORS=np.array([[0.5,0.5,0.5],[1,0,0],[0,1,0],[0,0,1],[1,0.5,0],[0,0,0]],dtype=float)

def save_ply(path, pts, colors):
    with open(path,'w') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'%len(pts))
        for p,c in zip(pts,colors): f.write(f"{p[0]} {p[1]} {p[2]} {int(c[0]*255)} {int(c[1]*255)} {int(c[2]*255)}\n")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pred_npz',required=True); ap.add_argument('--meta_json',required=False); ap.add_argument('--save_dir',required=True); args=ap.parse_args()
    os.makedirs(args.save_dir,exist_ok=True); d=np.load(args.pred_npz)
    pts=d['points']; gt=d['gt_labels']; pd=d['pred_labels']
    save_ply(f"{args.save_dir}/gt_colored.ply",pts,COLORS[gt]); save_ply(f"{args.save_dir}/pred_colored.ply",pts,COLORS[pd])
    err=np.tile(np.array([0.7,0.7,0.7]), (pts.shape[0],1)); err[gt!=pd]=np.array([1,0,1]); save_ply(f"{args.save_dir}/error_highlight.ply",pts,err)
if __name__=='__main__': main()
