from pathlib import Path
import hashlib,random,shutil
base=Path(__file__).resolve().parent
root=base.parent/'LPBlur'
def ids(f):
    return {hashlib.sha256((root/k/f).read_bytes()).digest() for k in ['blur','sharp']}
if __name__=='__main__':
    test=(base/'sample.txt').read_text().splitlines()
    seen=set().union(*(ids(f) for f in test))
    pool=sorted({p.name for p in (root/'blur').glob('*.jpg')}-set(test))
    random.Random(2026).shuffle(pool)
    chosen=[]
    for f in pool:
        h=ids(f)
        if h&seen:continue
        chosen.append(f)
        seen.update(h)
        if len(chosen)==8000:break
    assert len(chosen)==8000
    for k,files in [('train',chosen[:7000]),('val',chosen[7000:])]:
        (base/(k+'.txt')).write_text('\n'.join(files))
        for name in files:
            for folder in ('blur','sharp'):
                shutil.copyfile(root/folder/name,base/'LPBlur'/folder/name)
