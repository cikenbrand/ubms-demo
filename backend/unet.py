"""Compact U-Net and native-size inference for the UBMS binary bubble mask."""
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn as nn

SIZE = 960
CHANNELS = (24, 48, 80, 128, 192)
ARCH = "ubms-unet-pixel-v4"
WEIGHTS = Path(__file__).resolve().parents[1] / "models/ubms-unet-v51.pt"


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
    )


class BubbleUNet(nn.Module):
    """Pack each 2x2 RGB patch into 12 channels, then predict its four pixel logits."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.PixelUnshuffle(2), block(12, CHANNELS[0]))
        levels = list(zip(CHANNELS, CHANNELS[1:]))
        self.down = nn.ModuleList(nn.Sequential(nn.MaxPool2d(2), block(i, o)) for i, o in levels)
        self.up = nn.ModuleList(nn.ConvTranspose2d(o, i, 2, stride=2) for i, o in reversed(levels))
        self.decoder = nn.ModuleList(block(i*2, i) for i, o in reversed(levels))
        self.head = nn.Sequential(nn.Conv2d(CHANNELS[0], 4, 1), nn.PixelShuffle(2))

    def forward(self, x):
        z = self.stem((x - .45) * 3)
        skips = []
        for down in self.down:
            skips.append(z)
            z = down(z)
        for up, decode, skip in zip(self.up, self.decoder, reversed(skips)):
            z = decode(torch.cat([up(z), skip], dim=1))
        return self.head(z)[:, 0]


def load_unet(path=WEIGHTS, device="cpu"):
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if ckpt["architecture"] != ARCH or ckpt["size"] != SIZE or not 0 < ckpt["threshold"] < 1:
        raise ValueError("Incompatible UBMS mask checkpoint")
    model = BubbleUNet()
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device=device, memory_format=torch.channels_last).eval()
    return model, ckpt["threshold"]


@torch.inference_mode()
def predict_pixels(model, bgr):
    """Return a probability per original pixel. Apply the saved cutoff after interpolation."""
    return predict_batch(model, [bgr])[0]


@torch.inference_mode()
def predict_batch(model, images, engine=None):
    """Letterbox equal-size frames together and restore each probability map before thresholding."""
    bgr = images[0]
    h, w = bgr.shape[:2]
    scale = SIZE / max(w, h)
    sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
    x, y = (SIZE-sw)//2, (SIZE-sh)//2
    canvas = np.full((len(images), SIZE, SIZE, 3), 114, np.uint8)
    area = np.s_[y:y+sh,x:x+sw]
    interp = cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    for i, image in enumerate(images):
        if image.shape != bgr.shape:
            raise ValueError('U-Net requires equal dimensions within a batch.')
        canvas[i][area] = cv.cvtColor(cv.resize(image, (sw, sh), interpolation=interp), cv.COLOR_BGR2RGB)
    device = next(model.parameters()).device
    tensor = torch.from_numpy(canvas).to(device).permute(0,3,1,2).float().div_(255)
    logits = model(tensor) if engine is None else engine(tensor)[0]
    probs = logits.float().sigmoid().cpu().numpy()
    return [cv.resize(prob[area], (w,h), interpolation=cv.INTER_LINEAR) for prob in probs]
