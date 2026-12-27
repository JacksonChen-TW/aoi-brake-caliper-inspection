"""Create box-prompted SAM2 masks for tightly cropped, upright images."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageOps


def segment(folder, output, source):
    import torch
    from transformers import Sam2Model, Sam2Processor
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    processor = Sam2Processor.from_pretrained(source)
    model = Sam2Model.from_pretrained(source, use_safetensors=True).eval().to(device)
    output.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for path in sorted(folder.glob('*.png')):
            dest=output/path.name
            if dest.exists():
                continue
            image=ImageOps.exif_transpose(Image.open(path)).convert('RGB')
            w,h=image.size
            box=[.05*w,.07*h,.95*w,.93*h]
            inputs=processor(images=image,input_boxes=[[box]],return_tensors='pt').to(device)
            result=model(**inputs,multimask_output=False)
            masks=processor.post_process_masks(result.pred_masks.cpu(),inputs['original_sizes'].cpu())[0]
            mask=masks[0,0].numpy().astype(np.uint8)
            Image.fromarray(mask*255).save(dest)
            print(path.name,round(mask.mean(),3),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--model',default='facebook/sam2.1-hiera-tiny')
    args=parser.parse_args()
    segment(args.images,args.output,args.model)
