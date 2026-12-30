"""
CLIP-ReID appearance features (ViT-B/16 image encoder, trained on MSMT17).

The network classes come from CLIP-ReID (https://github.com/Syliz517/CLIP-ReID),
which adapted them from OpenAI CLIP (https://github.com/openai/CLIP).
Both are MIT licensed:

  Copyright (c) 2023 Syliz517
  Copyright (c) 2021 OpenAI

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
"""
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

HEIGHT, WIDTH, PATCH = 256, 128, 16
FEATURE_SIZE = 768 + 512
LEFT_HIP, RIGHT_HIP = 11, 12          # COCO keypoints


class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.type(torch.float32)).type(x.dtype)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads)
        self.ln_1 = LayerNorm(width)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(width, width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(width * 4, width)),
        ]))
        self.ln_2 = LayerNorm(width)

    def forward(self, x):
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width, layers, heads):
        super().__init__()
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads)
                                         for _ in range(layers)])


class VisionTransformer(nn.Module):
    def __init__(self, rows=HEIGHT // PATCH, cols=WIDTH // PATCH, width=768,
                 layers=12, heads=12, output_dim=512):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, PATCH, PATCH, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros(rows * cols + 1, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(torch.zeros(width, output_dim))

    def forward(self, x):
        """The class token of the last layer, before and after the CLIP projection."""
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        first = self.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([first, x], dim=1) + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).permute(1, 0, 2)
        for block in self.transformer.resblocks:
            x = block(x)
        x = self.ln_post(x.permute(1, 0, 2))
        return torch.cat([x[:, 0], (x @ self.proj)[:, 0]], 1)


def load_clip_reid(weights, device):
    if not Path(weights).exists():
        raise SystemExit(f"{weights} is missing. Run ./download_weights.sh first.")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    prefix = "image_encoder."
    net = VisionTransformer()
    net.load_state_dict({k[len(prefix):]: v.float() for k, v in state.items()
                         if k.startswith(prefix)}, strict=True)
    return net.eval().to(device)


def upper_body(crop, keypoints, top):
    """
    Cut the box just below the hips. Seated people are hidden below that by desks
    and monitors, so the legs would only add furniture to the photo.
    """
    hips = [keypoints[j, 1] - top for j in (LEFT_HIP, RIGHT_HIP) if keypoints[j, 2] > .5]
    y = float(np.mean(hips)) if hips else 0
    return crop[:int(min(crop.shape[0], y * 1.05))] if y > 40 else crop


def preprocess(crop):
    rgb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (WIDTH, HEIGHT),
                     interpolation=cv2.INTER_AREA)
    return ((rgb / 255. - .5) / .5).transpose(2, 0, 1).astype(np.float32)


def extract(net, photos, device):
    """Features of length 1 for a list of preprocessed photos."""
    with torch.inference_mode():
        out = net(torch.from_numpy(np.stack(photos)).to(device))
        return nn.functional.normalize(out, dim=1).cpu().numpy()
