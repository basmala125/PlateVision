"""Run from the project folder. Writes a separate checkpoint for retraining."""
import argparse,random,time,csv
import torch
import torch.nn.functional as F
import numpy as np
from model import ResidualUNet
from plate import BASE, FILES, read_pair

def loss(y,t):
    # SSIM on non-overlapping 8x8 windows, normalized dynamic range.
    u,v,uu,vv,uv=F.avg_pool2d(torch.cat([y,t,y*y,t*t,y*t],1),8).chunk(5,1)
    score=((2*u*v+.0001)*(2*(uv-u*v)+.0009))/((u*u+v*v+.0001)*(uu+vv-u*u-v*v+.0009))
    return F.l1_loss(y,t)+.2*(1-score.mean())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--lr',type=float,default=.0001)
    args=parser.parse_args()
    torch.manual_seed(27)
    random.seed(27)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(device,args,flush=True)
    model=ResidualUNet().to(device,memory_format=torch.channels_last)
    optim=torch.optim.Adam(model.parameters(),lr=args.lr)
    train,val=[(BASE/f).read_text().splitlines() for f in ('train.txt','val.txt')]
    assert len(set(train+val+list(FILES)))==9000
    def cache(names):
        return torch.from_numpy(np.stack([read_pair(n) for n in names]))
    a,b=cache(train),cache(val)
    def batch(data):
        z=data.to(device).float()/255
        return z[:,:1],z[:,1:]
    best=float('inf')
    with (BASE/'retrain.csv').open('w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['epoch','train_loss','validation_loss','seconds'])
        for epoch in range(1,args.epochs+1):
            start=time.time()
            model.train()
            running=0
            for ids in torch.randperm(len(train)).split(args.batch):
                # One aligned random patch per pair per epoch.
                r=random.randint(0,64)
                c=random.randint(0,176)
                x,t=batch(a[ids,:,r:r+48,c:c+48])
                optim.zero_grad(set_to_none=True)
                error=loss(model(x),t)
                error.backward()
                optim.step()
                running+=error.detach().item()*len(ids)
            model.eval()
            with torch.inference_mode():
                total=0
                for data in b.split(args.batch):
                    x,t=batch(data)
                    total+=loss(model(x).clamp(0,1),t).item()*len(data)
            score=total/len(val)
            if score<best:
                torch.save(model.state_dict(),BASE/'retrained.pt')
                best=score
            row=[epoch,running/len(train),score,round(time.time()-start,2)]
            log.writerow(row)
            f.flush()
            print(row,flush=True)
if __name__=='__main__':main()
