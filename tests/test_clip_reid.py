import numpy as np
import pytest
import torch

from clip_reid import FEATURE_SIZE, VisionTransformer, load_clip_reid, preprocess, upper_body


def keypoints(hip_y, confidence=.9):
    k = np.zeros((17, 3))
    k[11:13] = (50, hip_y, confidence)
    return k


def test_photo_is_cut_just_below_the_hips():
    crop = np.zeros((400, 100, 3), np.uint8)
    assert upper_body(crop, keypoints(300), top=100).shape[0] == 210       # (300 - 100) * 1.05
    assert upper_body(crop, keypoints(300, .2), top=100).shape[0] == 400   # hips not seen
    assert upper_body(crop, keypoints(120), top=100).shape[0] == 400       # too little left


def test_preprocess_scales_to_the_model_input():
    x = preprocess(np.full((90, 40, 3), 255, np.uint8))
    assert x.shape == (3, 256, 128) and x.dtype == np.float32
    assert x == pytest.approx(1)


def test_feature_joins_both_class_tokens():
    net = VisionTransformer(layers=1).eval()
    with torch.inference_mode():
        assert net(torch.zeros(2, 3, 256, 128)).shape == (2, FEATURE_SIZE)


def test_missing_weights_say_what_to_do(tmp_path):
    with pytest.raises(SystemExit, match="download_weights"):
        load_clip_reid(tmp_path / "none.pth", "cpu")
