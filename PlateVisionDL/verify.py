"""Check the three manifests and verify inference in a fresh Python process."""
import hashlib
import torch
from model import network,restore
from plate import BASE,read_pair,enhance,panel,quality,ocr
import numpy as np

if __name__=='__main__':
    used=set()
    for k,n in [('sample',1000),('train',7000),('val',1000)]:
        names=(BASE/(k+'.txt')).read_text().splitlines()
        assert len(names)==len(set(names))==n
        digests={hashlib.sha256((BASE/'LPBlur'/side/f).read_bytes()).digest()
                 for side in ('blur','sharp') for f in names}
        assert not (digests & used)
        used.update(digests)
        print(k,n,'pairs')
    test=(BASE/'sample.txt').read_text().splitlines()
    for f in [test[0],test[-1]]:
        x,r=read_pair(f)
        images=enhance(x)
        assert len(images)==9
        y=images['Residual U-Net']
        assert y.shape==x.shape and y.dtype==np.uint8 and np.array_equal(y,restore(x))
        assert len(ocr(y))==6 and np.isfinite(quality(y,r)['SSIM'])
        assert panel({**images,'Reference':r}).shape==(282,1160)
    print('Verified checkpoint and split integrity')
