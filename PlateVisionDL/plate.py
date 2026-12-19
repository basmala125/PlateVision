"""LPBlur evaluation of classical filters and a trained residual U-Net."""
from model import restore
from pathlib import Path
import hashlib, zipfile, urllib.request, shutil, string
import cv2 as cv
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity
from functools import lru_cache

BASE=Path(__file__).resolve().parent
FILES=(BASE/'sample.txt').read_text().splitlines()
OUT=BASE/'results'
URL='https://drive.usercontent.google.com/download?id=1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S&export=download&confirm=t'
SHA='2086d3847af4668e98bc63c79795c0f309f542eccf67b20660974587fc926ecb'

def prepare():
    data=BASE/'LPBlur'
    paths=[Path(k)/f for k in ('blur','sharp') for f in FILES]
    if not all((data/p).is_file() for p in paths):
        archive=BASE/'LPBlur.zip'
        if not archive.exists():
            print('Downloading LPBlur (107 MB)...')
            tmp=archive.with_suffix('.part')
            urllib.request.urlretrieve(URL,tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=SHA:
                raise IOError('Download changed or blocked. See README for manual extraction.')
            tmp.replace(archive)
        with zipfile.ZipFile(archive) as z:
            for p in paths:
                target=data/p
                target.parent.mkdir(exist_ok=True,parents=True)
                with z.open('LPBlur/'+p.as_posix()) as src,target.open('wb') as dst:
                    shutil.copyfileobj(src,dst)
    assert len(set(FILES))==len(FILES)==1000
    return data

def read_pair(name):
    def load(folder):
        raw=cv.imdecode(np.fromfile(BASE/'LPBlur'/folder/name,np.uint8),cv.IMREAD_COLOR)
        if raw is None: raise ValueError(name)
        gray=cv.cvtColor(raw,cv.COLOR_BGR2GRAY)
        return cv.resize(gray,(224,112),interpolation=cv.INTER_AREA)
    return load('blur'),load('sharp')

def byte(x):
    return np.clip(np.rint(x),0,255).astype('uint8')

def wiener(x):
    # Fixed horizontal motion PSF. Reflect padding limits wrap-around.
    a=np.pad(x.astype(float),12,mode='reflect')
    psf=np.zeros_like(a)
    psf[0,:5]=0.2
    H=np.fft.fft2(np.roll(psf,-2,axis=1))
    K=0.045
    inverse=(1+K)*H.conj()/(abs(H)**2+K)
    return byte(np.fft.ifft2(np.fft.fft2(a)*inverse).real[12:-12,12:-12])

def enhance(x):
    smooth=cv.GaussianBlur(x,(0,0),1.5)
    return {'Input':x,'HE':cv.equalizeHist(x),
            'CLAHE':cv.createCLAHE(2.0,(8,4)).apply(x),
            'Gamma':byte(255*(x/255.)**0.65),
            'Unsharp':cv.addWeighted(x,2,smooth,-1,0),
            'Wiener':wiener(x),'Gaussian':cv.GaussianBlur(x,(3,3),0.8),
            'Median':cv.medianBlur(x,3),'Residual U-Net':restore(x)}

def quality(x,ref):
    mse=np.mean((x.astype(float)-ref)**2)
    grad=lambda a: np.hypot(*np.gradient(a.astype(float)))
    g=grad(ref)
    flat=g<3
    residual=(x.astype(float)-cv.GaussianBlur(x,(3,3),.8))-(ref.astype(float)-cv.GaussianBlur(ref,(3,3),.8))
    return dict(edge_error=np.abs(grad(x)-g).mean(),flat_error=np.abs(residual[flat]).mean(),MSE=mse,PSNR=10*np.log10(255**2/mse) if mse else np.inf,
                SSIM=structural_similarity(x,ref,data_range=255))

# OCR uses synthetic glyphs only. No training or reference image at inference.
ALPHABET=string.ascii_uppercase.replace('I','').replace('O','')+string.digits
def glyph(a):
    x,y,w,h=cv.boundingRect(a)
    if not w: return np.zeros(864)
    a=cv.resize(a[y:y+h,x:x+w],(24,36),interpolation=cv.INTER_AREA)
    v=cv.GaussianBlur(a,(3,3),.8).astype(float).ravel()
    return v/(np.linalg.norm(v)+1e-8)

@lru_cache(None)
def templates():
    bank=[]
    for ch in ALPHABET:
        for font in (cv.FONT_HERSHEY_SIMPLEX,cv.FONT_HERSHEY_DUPLEX):
            for thickness in (3,6):
                a=np.zeros((90,90),np.uint8)
                cv.putText(a,ch,(5,72),font,2.6,255,thickness)
                bank.append(glyph(a))
    return np.array(bank)

def ocr(x):
    # Fixed layout for standard seven-symbol Chinese plates, excluding province.
    a=x[20:92,32:214]
    mask=cv.threshold(a,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)[1]
    if mask.mean()>127: mask=255-mask
    centers=[19,49,77,104,132,160]
    # Locate inter-character valleys near expected boundaries.
    proj=np.count_nonzero(mask,axis=0)
    cuts=[0]
    for pos in centers:
        lo,hi=pos+6,min(pos+21,len(proj))
        cuts.append(lo+np.argmin(proj[lo:hi]+.55*abs(np.arange(lo,hi)-pos-13)))
    vectors=[]
    for left,right in zip(cuts,cuts[1:]):
        part=mask[:,left:right]
        n,lab,stats,_=cv.connectedComponentsWithStats(part)
        clean=np.zeros_like(part)
        for j in range(1,n):
            if stats[j,3]>=12 and stats[j,4]>=30: clean[lab==j]=255
        vectors.append(glyph(clean))
    scores=np.einsum('ij,kj->ik',vectors,templates()).reshape(6,len(ALPHABET),4).max(2)
    scores[0,-10:]=-1
    return ''.join(ALPHABET[s.argmax()] if s.max()>.45 else '?' for s in scores)

def panel(images):
    tiles=[]
    for name,x in images.items():
        tile=cv.copyMakeBorder(x,25,4,4,4,cv.BORDER_CONSTANT,value=25)
        cv.putText(tile,name,(8,18),0,.5,240,1,cv.LINE_AA)
        tiles.append(tile)
    return np.vstack([np.hstack(tiles[i:i+5]) for i in (0,5)])

def evaluate(progress=None):
    labels=pd.read_csv(BASE/'labels.csv').set_index('file').text.to_dict()
    assert set(labels)<=set(FILES) and all(len(t)==6 for t in labels.values())
    rows=[]
    (OUT/'examples').mkdir(parents=True,exist_ok=True)
    for i,name in enumerate(FILES):
        x,ref=read_pair(name)
        images=enhance(x)
        if i<12:
            panel_img=panel({**images,'Sharp reference':ref})
            cv.imencode('.png',panel_img)[1].tofile(OUT/'examples'/(name[:-4]+'.png'))
        truth=labels.get(name)
        for method,y in images.items():
            pred=ocr(y)
            hits=sum(a==b for a,b in zip(pred,truth)) if truth else np.nan
            rows.append(dict(file=name,method=method,brightness=x.mean(),contrast=x.std(),
                **quality(y,ref),prediction=pred,truth=truth,character_pct=100*hits/6,
                exact_pct=100.*(pred==truth) if truth else np.nan))
        if progress and (i+1)%10==0: progress(i+1)
        if (i+1)%100==0: print(i+1,'pairs processed')
    df=pd.DataFrame(rows)
    assert len(df)==9*len(FILES)
    base=df[df.method=='Input'].set_index('file')
    df['SSIM_gain']=df.SSIM-df.file.map(base.SSIM)
    df['light']=np.where(df.brightness<80,'Dark proxy','Other')
    cols=["PSNR","SSIM","MSE","SSIM_gain","character_pct","exact_pct","edge_error","flat_error"]
    summary=df.groupby('method',sort=False)[cols].mean()
    df.to_csv(OUT/'measurements.csv',index=False)
    summary.to_csv(OUT/'summary.csv')
    df.groupby(['light','method'])[cols[:4]].agg(['mean','count']).to_csv(OUT/'lighting.csv')
    return df,summary

if __name__=='__main__':
    prepare()
    print(evaluate()[1])
