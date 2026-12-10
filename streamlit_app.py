import os, json, glob
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import segmentation_models_pytorch as smp
from safetensors.torch import load_file
from PIL import Image
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, 'config.json')))
PRE = json.load(open(os.path.join(HERE, 'preprocessor_config.json')))
LABELS = [CFG['id2label'][str(i)] for i in range(CFG['num_labels'])]
H, W = PRE['size']['height'], PRE['size']['width']
MEAN, STD = PRE['image_mean'][0], PRE['image_std'][0]
PP = CFG['postprocess']
COLORS = np.array([[255, 60, 60], [60, 220, 60], [70, 120, 255], [255, 220, 40]], np.float32)
COLOR_NAMES = ['red', 'green', 'blue', 'yellow']


class UpWrap(nn.Module):
    # upsample the input to 1.5x, run the U-Net, resize the output back to 128 x 800
    def __init__(self, net, size, out_size):
        super().__init__()
        self.net, self.size, self.out_size = net, size, out_size

    def forward(self, x):
        x = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        return F.interpolate(self.net(x), size=self.out_size, mode='bilinear', align_corners=False)


@st.cache_resource
def load_model():
    net = smp.Unet(CFG['encoder_name'], encoder_weights=None, in_channels=CFG['in_channels'], classes=CFG['num_labels'])
    model = UpWrap(net, tuple(CFG['input_size']), tuple(CFG['output_size']))
    sd = load_file(os.path.join(HERE, 'model.safetensors'))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return model.eval()


def preprocess(pil_img):
    g = pil_img.convert('L')
    if g.size != (W, H):
        g = g.resize((W, H), Image.BILINEAR)
    arr = np.asarray(g, np.float32) / 255
    return arr, torch.from_numpy((arr - MEAN) / STD)[None, None]


@torch.inference_mode()
def probabilities(model, x, tta):
    flips = CFG['tta_flips'] if tta else [[]]
    ps = []
    for f in flips:
        p = torch.sigmoid(model(x.flip(f) if f else x))
        ps.append(p.flip(f) if f else p)
    return torch.stack(ps).mean(0)[0]


def predict(model, pil_img, tta):
    arr, x = preprocess(pil_img)
    pr = probabilities(model, x, tta)
    mask = pr > torch.tensor(PP['threshold']).view(-1, 1, 1)
    rows, found = [], []
    for k, name in enumerate(LABELS):
        peak = float(pr[k].max())
        keep = int(mask[k].sum()) >= PP['min_area'][k] and peak >= PP['min_peak'][k]
        if not keep:
            mask[k] = False
        rows.append({'defect': name, 'detected': 'yes' if keep else 'no',
                     'predicted pixels': int(mask[k].sum()), 'peak probability': round(peak, 3)})
        if keep:
            found.append(name)
    out = np.repeat(arr[:, :, None], 3, 2) * 255
    for k in range(len(LABELS)):
        m = mask[k].numpy()
        out[m] = 0.5 * out[m] + 0.5 * COLORS[k]
    return out.astype(np.uint8), found, rows


st.set_page_config(page_title='SurfaceGuard AI', layout='wide')
st.title('SurfaceGuard AI: Industrial Surface Anomaly Segmentation')
st.markdown('**Aashish | Roll No: 23f3001835** | IIT Madras BS Data Science | DL & GenAI Project (T3-2026)')
st.write('Pick a sample or upload a grayscale surface image (128 x 800). The model finds the four defect types and marks '
         'their pixels: ' + ', '.join(f'**{n}** {c}' for n, c in zip(LABELS, COLOR_NAMES)) + '.')

samples = sorted(glob.glob(os.path.join(HERE, 'samples', '*.jpg')))
left, right = st.columns(2)
with left:
    source = st.radio('Image source', ['Sample image', 'Upload image'], horizontal=True)
    img = None
    if source == 'Sample image' and samples:
        name = st.selectbox('Sample (from the training set)', [os.path.basename(p) for p in samples])
        img = Image.open(os.path.join(HERE, 'samples', name))
    else:
        up = st.file_uploader('Surface image', type=['jpg', 'jpeg', 'png'])
        if up is not None:
            img = Image.open(up)
    tta = st.checkbox('Flip test-time augmentation (4x slower, slightly better)', value=False)
    run = st.button('Segment defects', type='primary')
    if img is not None:
        st.image(img, caption='Input image', use_container_width=True)
with right:
    if run:
        if img is None:
            st.warning('Pick or upload an image first.')
        else:
            with st.spinner('Running the model...'):
                out, found, rows = predict(load_model(), img, tta)
            st.image(out, caption='Predicted defect masks', use_container_width=True)
            st.success('Defects found: ' + ', '.join(found) if found else 'No defect found.')
            st.dataframe(rows, use_container_width=True, hide_index=True)

st.caption('Model: U-Net with an ImageNet-pretrained ResNet-34 encoder, input upsampled 1.5x, per-class threshold, '
           'minimum-area and minimum-peak rules. Roll No: 23f3001835')
