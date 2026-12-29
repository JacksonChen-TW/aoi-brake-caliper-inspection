"""Score a new crop. Load only trusted local joblib checkpoints."""
import argparse
import joblib
from local61 import features, rank, decode


def predict(checkpoint,image,mask,centers=''):
    old = decode(centers)
    if centers and len(old)<3:
        raise ValueError('Need at least three ordered LoRA centers')
    return rank(joblib.load(checkpoint),features(image,mask),old)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('checkpoint','image','mask'):
        p.add_argument(a)
    p.add_argument('--centers',default='',help='V6.0 centers on 518 canvas, quoted x,y pairs separated by spaces')
    print(predict(**vars(p.parse_args())))
