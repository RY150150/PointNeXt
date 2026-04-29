import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import argparse, os, yaml, numpy as np, torch
from torch.utils.data import DataLoader
from datasets.bucket_dataset import BucketDataset
from models.geobucketnet import GeoBucketNet
from tools.bucket.train_bucket import collate, run_epoch

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cfg',required=True); ap.add_argument('--ckpt',required=True); args=ap.parse_args()
    cfg=yaml.safe_load(open(args.cfg)); ds=BucketDataset(**cfg['dataset']['test']); dl=DataLoader(ds,batch_size=cfg['training']['batch_size'],shuffle=False,collate_fn=collate)
    device='cuda' if torch.cuda.is_available() else 'cpu'; m=GeoBucketNet(**cfg['model']).to(device)
    ck=torch.load(args.ckpt,map_location=device); m.load_state_dict(ck['model'])
    loss,oa,ma,mi,ious=run_epoch(m,dl,None,device,cfg['model'].get('boundary_loss_weight',0.5))
    os.makedirs('outputs/bucket/predictions',exist_ok=True)
    m.eval()
    for b in dl:
        pos,x,y=b['pos'].to(device),b['x'].to(device),b['y'].to(device); out=m(pos,x if x.shape[-1]>0 else None)
        pred=out['seg_logits'].argmax(1).cpu().numpy()
        for i,sid in enumerate(b['sample_id']):
            d={'points':b['pos'][i].numpy(),'gt_labels':b['y'][i].numpy(),'pred_labels':pred[i]}
            if 'boundary_logits' in out: d['boundary_pred']=(torch.sigmoid(out['boundary_logits'][i])>0.5).cpu().numpy().astype(np.int64)
            np.savez(f'outputs/bucket/predictions/{sid}_pred.npz',**d)
    print({'OA':oa,'mAcc':ma,'mIoU':mi,'per_class_IoU':ious})
if __name__=='__main__': main()
