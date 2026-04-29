import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import argparse, csv, os, yaml, torch, numpy as np
from torch.utils.data import DataLoader
from datasets.bucket_dataset import BucketDataset
from models.geobucketnet import GeoBucketNet

def collate(batch):
    out={k:[] for k in batch[0].keys()}
    for b in batch:
        for k,v in b.items(): out[k].append(v)
    for k in ['pos','x','y']:
        out[k]=torch.stack(out[k],0)
    if 'boundary' in out: out['boundary']=torch.stack(out['boundary'],0)
    return out

def miou(pred, gt, nc=6):
    ious=[]
    for c in range(nc):
        inter=((pred==c)&(gt==c)).sum(); union=((pred==c)|(gt==c)).sum(); ious.append(inter/(union+1e-6))
    return float(np.mean(ious)), ious

def run_epoch(model, dl, opt=None, device='cpu', bw=0.5):
    train=opt is not None; model.train(train); total=0; ps=[]; gs=[]
    for b in dl:
        pos,x,y=b['pos'].to(device),b['x'].to(device),b['y'].to(device)
        out=model(pos,x if x.shape[-1]>0 else None)
        loss=torch.nn.functional.cross_entropy(out['seg_logits'], y)
        if 'boundary_logits' in out and 'boundary' in b:
            bl=torch.nn.functional.binary_cross_entropy_with_logits(out['boundary_logits'], b['boundary'].float().to(device)); loss=loss+bw*bl
        if train: opt.zero_grad(); loss.backward(); opt.step()
        total+=loss.item(); ps.append(out['seg_logits'].argmax(1).detach().cpu().numpy()); gs.append(y.cpu().numpy())
    p=np.concatenate(ps,0); g=np.concatenate(gs,0); oa=float((p==g).mean()); ma=np.mean([(p[g==c]==c).mean() if (g==c).any() else 0 for c in range(6)])
    m,ious=miou(p,g)
    return total/max(len(dl),1), oa, ma, m, ious

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cfg',required=True); ap.add_argument('--resume',default=''); args=ap.parse_args()
    cfg=yaml.safe_load(open(args.cfg))
    tr=BucketDataset(**cfg['dataset']['train']); va=BucketDataset(**cfg['dataset']['val'])
    dl=DataLoader(tr,batch_size=cfg['training']['batch_size'],shuffle=True,collate_fn=collate)
    vl=DataLoader(va,batch_size=cfg['training']['batch_size'],shuffle=False,collate_fn=collate)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    mcfg=cfg['model']; model=GeoBucketNet(**mcfg).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['training']['lr'])
    best=-1; os.makedirs('outputs/bucket/checkpoints',exist_ok=True); os.makedirs('outputs/bucket/logs',exist_ok=True)
    rows=[]
    for e in range(cfg['training']['epochs']):
        tl,*_=run_epoch(model,dl,opt,device,mcfg.get('boundary_loss_weight',0.5)); vloss,oa,ma,mi,ious=run_epoch(model,vl,None,device,mcfg.get('boundary_loss_weight',0.5))
        rows.append([e+1,tl,vloss,oa,ma,mi,*ious])
        if mi>best: best=mi; torch.save({'model':model.state_dict(),'cfg':cfg},'outputs/bucket/checkpoints/best.pth')
    with open('outputs/bucket/logs/train_log.csv','w',newline='') as f: csv.writer(f).writerows([['epoch','train_loss','val_loss','OA','mAcc','mIoU','IoU0','IoU1','IoU2','IoU3','IoU4','IoU5'],*rows])
if __name__=='__main__': main()
