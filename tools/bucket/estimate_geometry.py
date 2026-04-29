import argparse, json, os, numpy as np, pandas as pd
from pathlib import Path
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

def est_one(pred):
    p=pred['points']; y=pred['pred_labels']
    b=p[y==0]
    if b.shape[0]<30:
        b=p[pred['gt_labels']==0]
    cen=b.mean(0); _,_,vh=np.linalg.svd(b-cen); n=vh[-1];
    if n[2]<0: n=-n
    pitch=np.rad2deg(np.arctan2(-n[0], n[2])); roll=np.rad2deg(np.arctan2(n[1], n[2]))
    yaw=np.rad2deg(np.arctan2(vh[0,1], vh[0,0]))
    xy=p[:,:2]; mins,maxs=xy.min(0),xy.max(0)
    L,W=(maxs-mins)[0],(maxs-mins)[1]
    h=np.percentile(p[y!=5,2],95)-np.percentile(b[:,2],5)
    return dict(length=float(abs(L)),width=float(abs(W)),height=float(abs(h)),yaw=float(yaw),pitch=float(pitch),roll=float(roll))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pred_dir',required=True); ap.add_argument('--meta_dir',required=True); ap.add_argument('--out_dir',required=True); args=ap.parse_args()
    os.makedirs(args.out_dir,exist_ok=True); rows=[]; failed=0
    for fp in sorted(Path(args.pred_dir).glob('*_pred.npz')):
        sid=fp.stem.replace('_pred',''); mp=Path(args.meta_dir)/f'{sid}.json'
        if not mp.exists(): continue
        meta=json.load(open(mp)); pred=np.load(fp)
        try:
            est=est_one(pred); status='ok'
        except Exception:
            failed+=1; status='failed'; est={k:np.nan for k in ['length','width','height','yaw','pitch','roll']}
        row={'sample_id':sid,'status':status,**est}
        for k in ['length','width','height','yaw','pitch','roll']:
            row[f'{k}_gt']=meta[k]; row[f'{k}_abs_error']=abs(est[k]-meta[k]) if status=='ok' else np.nan
        rows.append(row)
    df=pd.DataFrame(rows); df.to_csv(Path(args.out_dir)/'geometry_results.csv',index=False)
    summary={}
    for k in ['length','width','height','yaw','pitch','roll']:
        errs=df[f'{k}_abs_error'].dropna(); summary[f'{k}_rmse']=float(np.sqrt((errs**2).mean())) if len(errs) else None
    summary['failed_rate']=failed/max(len(rows),1)
    with open(Path(args.out_dir)/'geometry_summary.json','w') as f: json.dump(summary,f,indent=2)
    print(summary)
if __name__=='__main__': main()
