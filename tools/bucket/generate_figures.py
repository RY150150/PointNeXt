import argparse, os, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--log_dir',required=True); ap.add_argument('--geometry_csv',required=True); ap.add_argument('--out_dir',required=True); args=ap.parse_args(); os.makedirs(args.out_dir,exist_ok=True)
    log=Path(args.log_dir)/'train_log.csv'
    if log.exists():
        df=pd.read_csv(log)
        plt.figure(); plt.plot(df['epoch'],df['train_loss']); plt.plot(df['epoch'],df['val_loss']); plt.legend(['train','val']); plt.savefig(Path(args.out_dir)/'training_loss_curve.png'); plt.close()
        plt.figure(); plt.plot(df['epoch'],df['mIoU']); plt.savefig(Path(args.out_dir)/'val_miou_curve.png'); plt.close()
        plt.figure(); cols=[f'IoU{i}' for i in range(6) if f'IoU{i}' in df.columns]; plt.bar(cols,[df[c].iloc[-1] for c in cols]); plt.savefig(Path(args.out_dir)/'per_class_iou_bar.png'); plt.close()
    gdf=pd.read_csv(args.geometry_csv)
    errs=[c for c in gdf.columns if c.endswith('_abs_error')]
    if errs:
        plt.figure(); plt.bar(errs,[gdf[c].dropna().mean() for c in errs]); plt.xticks(rotation=45,ha='right'); plt.tight_layout(); plt.savefig(Path(args.out_dir)/'geometry_error_bar.png'); plt.close()
    gdf[errs].mean().to_csv(Path(args.out_dir)/'geometry_summary_table.csv')
    pd.DataFrame([{'model':'GeoBucketNet','mIoU':'see val_miou_curve'}]).to_csv(Path(args.out_dir)/'ablation_table.csv',index=False)
if __name__=='__main__': main()
