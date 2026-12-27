"""Generate a reproducible lighting-shift fixture, not a production benchmark."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aoi.synthetic import synthetic_caliper


def generate(root):
    import numpy as np
    from PIL import Image
    root.mkdir(parents=True,exist_ok=False)
    rows=['part_id,view,split,domain,qc,image,usable']
    for i in range(16):
        img=np.array(synthetic_caliper(seed=i,defect=i>=12),dtype=float)
        if i>=4:
            img=img*[1.25,1.05,.8]+12
        Image.fromarray(np.clip(img,0,255).astype('uint8')).save(root/f'{i}.png')
        rows.append(f"{i},front,{'train' if i<8 else 'val'},{'lab' if i<4 else 'factory'},{'NG' if i>=12 else 'OK'},{i}.png,1")
    (root/'manifest.csv').write_text('\n'.join(rows))


if __name__=='__main__':
    generate(Path(sys.argv[1]))
