import os, json, glob
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import segmentation_models_pytorch as smp
from safetensors.torch import load_file
from PIL import Image
import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, 'config.json')))
PRE = json.load(open(os.path.join(HERE, 'preprocessor_config.json')))
LABELS = [CFG['id2label'][str(i)] for i in range(CFG['num_labels'])]    # output channel -> defect name
H, W = PRE['size']['height'], PRE['size']['width']
MEAN, STD = PRE['image_mean'][0], PRE['image_std'][0]
PP = CFG['postprocess']
COLORS = np.array([[255, 60, 60], [60, 220, 60], [70, 120, 255], [255, 220, 40]], np.float32)   # a, b, c, d


class UpWrap(nn.Module):
    # upsample the input to 1.5x, run the U-Net, resize the output back to 128 x 800
    def __init__(self, net, size, out_size):
        super().__init__()
        self.net, self.size, self.out_size = net, size, out_size

    def forward(self, x):
        x = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        return F.interpolate(self.net(x), size=self.out_size, mode='bilinear', align_corners=False)


def load_model():
    net = smp.Unet(CFG['encoder_name'], encoder_weights=None, in_channels=CFG['in_channels'], classes=CFG['num_labels'])
    model = UpWrap(net, tuple(CFG['input_size']), tuple(CFG['output_size']))
    sd = load_file(os.path.join(HERE, 'model.safetensors'))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return model.eval()


MODEL = load_model()


def preprocess(img):
    # any uploaded image -> grayscale 128 x 800 -> scaled to [0, 1] -> normalised like in training
    g = Image.fromarray(img).convert('L')
    if g.size != (W, H):
        g = g.resize((W, H), Image.BILINEAR)
    arr = np.asarray(g, np.float32) / 255
    return arr, torch.from_numpy((arr - MEAN) / STD)[None, None]


@torch.inference_mode()
def probabilities(x, tta):
    # probability map per defect type, optionally averaged over 4 flips
    flips = CFG['tta_flips'] if tta else [[]]
    ps = []
    for f in flips:
        p = torch.sigmoid(MODEL(x.flip(f) if f else x))
        ps.append(p.flip(f) if f else p)
    return torch.stack(ps).mean(0)[0]


def predict(img, tta=False):
    if img is None:
        return None, 'Upload an image first.', []
    arr, x = preprocess(img)
    pr = probabilities(x, tta)
    mask = pr > torch.tensor(PP['threshold']).view(-1, 1, 1)
    rows, found = [], []
    for k, name in enumerate(LABELS):
        peak = float(pr[k].max())
        keep = int(mask[k].sum()) >= PP['min_area'][k] and peak >= PP['min_peak'][k]
        if not keep:
            mask[k] = False
        rows.append([name, 'yes' if keep else 'no', int(mask[k].sum()), round(peak, 3)])
        if keep:
            found.append(name)
    out = np.repeat(arr[:, :, None], 3, 2) * 255
    for k in range(len(LABELS)):
        m = mask[k].numpy()
        out[m] = 0.5 * out[m] + 0.5 * COLORS[k]
    text = 'Defects found: ' + ', '.join(found) if found else 'No defect found.'
    return out.astype(np.uint8), text, rows


SAMPLES = sorted(glob.glob(os.path.join(HERE, 'samples', '*.jpg')))

with gr.Blocks(title='SurfaceGuard AI') as demo:
    gr.Markdown('# SurfaceGuard AI: Industrial Surface Anomaly Segmentation\n'
                '**Aashish | Roll No: 23f3001835** | IIT Madras BS Data Science | DL & GenAI Project (T3-2026)')
    gr.Markdown('Upload a grayscale surface image (128 x 800). The model finds the four defect types '
                'and marks their pixels: **defect_a** red, **defect_b** green, **defect_c** blue, **defect_d** yellow.')
    with gr.Row():
        with gr.Column():
            inp = gr.Image(label='Surface image', type='numpy')
            tta = gr.Checkbox(label='Flip test-time augmentation (4x slower, slightly better)', value=False)
            btn = gr.Button('Segment defects', variant='primary')
        with gr.Column():
            out_img = gr.Image(label='Predicted defect masks')
            summary = gr.Markdown()
            table = gr.Dataframe(headers=['defect', 'detected', 'predicted pixels', 'peak probability'], label='Per defect type')
    btn.click(predict, [inp, tta], [out_img, summary, table])
    if SAMPLES:
        gr.Examples(examples=[[p] for p in SAMPLES], inputs=[inp], label='Sample images (from the training set)')
    gr.Markdown('Model: U-Net with an ImageNet-pretrained ResNet-34 encoder, input upsampled 1.5x, '
                'per-class threshold, minimum-area and minimum-peak rules. Roll No: 23f3001835')

if __name__ == '__main__':
    demo.launch(share=os.getenv('SHARE') == '1')
