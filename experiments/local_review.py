"""V4.14: zoom into up to three separated local contrast candidates per crop.

Run python experiments/local_review.py images masks pairs.csv new_dir --offline
with V4.13 image,reference,hold columns and the same DINO environment.
Use --model to select a local weights folder. Yellow squares are review
windows, not defect bounds. Coordinates are zero-based in the input crop.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from fusion import SIDE, field, fuse, risks
from spatial import describe, register, encoder


def unpad(heat, shape):
    h,w = shape
    ratio = SIDE/max(w,h)
    a,b = round(w*ratio),round(h*ratio)
    x,y = (SIDE-a)//2,(SIDE-b)//2
    return cv2.resize(heat[y:y+b,x:x+a], (w,h))


def detail(gray, mask):
    # Morphological residuals at native crop resolution. Avoid mask silhouettes.
    gray = cv2.GaussianBlur(gray,(3,3),.7)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    light = cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,k)
    dark = cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,k)
    valid = cv2.erode(mask.astype('uint8'),np.ones((19,19),np.uint8),borderValue=0)
    strength = cv2.GaussianBlur(np.maximum(light,dark).astype('float32'),(5,5),1)
    return np.clip(strength/40,0,1)*valid


def locate(heat, gray, mask):
    # Keep broad anomalies even when local texture is weak.
    texture = detail(gray,mask)
    score = heat * (.65+.35*texture) * mask
    radius = max(1,round(max(gray.shape)*.07))
    result = []
    for _ in range(3):
        y,x = map(int,np.unravel_index(score.argmax(),score.shape))
        if score[y,x] <= 0:
            break
        result.append((x,y,radius,float(heat[y,x]),float(texture[y,x])))
        score[max(0,y-2*radius):y+2*radius+1,max(0,x-2*radius):x+2*radius+1] = 0
    return result


def run(images,masks,pairs,output,extract):
    with pairs.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    names = {r['image'] for r in rows}
    if (not rows or len(names)!=len(rows) or names.intersection(r['reference'] for r in rows)
            or any(r['hold'] not in ('0','1') for r in rows)):
        raise ValueError('Require unique queries, separate references and binary hold flags')
    output.mkdir(parents=True,exist_ok=False)
    refs = {}
    with (output/'locations.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('image reference hold panel rank x y radius heat texture edge bright'.split())
        for i,row in enumerate(rows):
            name,ref = row['image'],row['reference']
            maps = []
            for size in (518,770):
                if (ref,size) not in refs:
                    refs[ref,size] = describe(images,masks,ref,extract,size)
                query = describe(images,masks,name,extract,size)
                if size == SIDE:
                    matrix,_,iou = register(query[0],refs[ref,size][0])
                    edge,bright = risks(query[0],query[3])
                    foreground = query[0]
                maps.append(field(query,refs[ref,size],matrix))
            valid = foreground & maps[0][1] & maps[1][1]
            _,heat = fuse(maps[0][0],maps[1][0],valid,edge,bright)
            image = Image.open(images/name).convert('RGB')
            mask = np.asarray(Image.open(masks/name).convert('L'))>127
            gray = np.asarray(image.convert('L'))
            locations = locate(unpad(heat,mask.shape),gray,mask)
            flags = [unpad(a.astype('float32'),mask.shape)>.5 for a in (edge,bright)]
            hold = int(row['hold']=='1' or iou<.75 or min(m[2] for m in maps)<.9 or not locations)
            file = f'{i:03}.jpg'
            panel = Image.new('RGB',(960,800),'#162738')
            overview = image.copy()
            draw = ImageDraw.Draw(overview)
            if not locations:
                writer.writerow([name,ref,hold,file]+['']*8)
            for j,(x,y,r,h,t) in enumerate(locations,1):
                box = (x-r,y-r,x+r,y+r)
                zoom = image.crop(box).resize((320,320),Image.Resampling.BICUBIC)
                panel.paste(zoom,((j-1)*320,480))
                draw.rectangle(box,outline='yellow',width=3)
                draw.text((max(0,x-r),max(0,y-r)),str(j),fill='yellow',
                          stroke_width=2,stroke_fill='black',font_size=24)
                writer.writerow([name,ref,hold,file,j,x,y,r,round(h,5),round(t,5),
                                 *[int(a[y,x]) for a in flags]])
            overview.thumbnail((960,480))
            panel.paste(overview,((960-overview.width)//2,(480-overview.height)//2))
            panel.save(output/file,quality=95)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('images','masks','pairs','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--model',default='facebook/dinov2-small')
    p.add_argument('--offline',action='store_true')
    args = p.parse_args()
    run(args.images,args.masks,args.pairs,args.output,encoder(args.model,args.offline))
