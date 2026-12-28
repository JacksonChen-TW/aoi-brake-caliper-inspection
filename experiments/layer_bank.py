"""Save four DINOv2 layer outputs, using the same canvas as V4.17."""
import argparse
from pathlib import Path
import numpy as np
from spatial import describe


def build(images,masks,output,model_path):
    import torch
    from transformers import Dinov2Model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Dinov2Model.from_pretrained(str(model_path),local_files_only=True,
                                        use_safetensors=True).eval().to(device)
    if model.config.num_hidden_layers != 12 or model.config.patch_size != 14:
        raise ValueError('Expect 12 blocks with 14 pixel patches')
    output.mkdir(parents=True,exist_ok=False)

    @torch.inference_mode()
    def extract(image):
        rgb = np.asarray(image,dtype=np.float32)/255
        x = (rgb-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        out = model(pixel_values=torch.from_numpy(x).permute(2,0,1)[None].to(device),
                    output_hidden_states=True)
        layers = [model.layernorm(out.hidden_states[i]) for i in (3,6,9)]
        tokens = torch.stack([v[0,1:] for v in layers+[out.last_hidden_state]],1).cpu().numpy()
        if tokens.shape[0]!=37**2:
            raise ValueError('Unexpected token count')
        return tokens.reshape(len(tokens),-1)

    for path in sorted(images.glob('*.png')):
        mask,features,xy,_ = describe(images,masks,path.name,extract)
        t = features.reshape(len(xy),4,-1)
        t = t/np.maximum(np.linalg.norm(t,axis=2,keepdims=True),1e-9)
        np.savez(output/(path.name+'.npz'),mask=mask,t=t,xy=xy)
        print(path.name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('images','masks','output','model'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    build(a.images,a.masks,a.output,a.model)
