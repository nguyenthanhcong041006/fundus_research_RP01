import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from rp01.experts.wrappers import load_expert

CKPT_DIR = Path("checkpoints")
_env_eyes = os.environ.get("RP01_EYES_REF_DIR")
EYES_DIR = Path(_env_eyes) if _env_eyes else Path("../eyes")

CKPTS = {
    "vessel": CKPT_DIR / "vessels" / "best_vessel_model.pth",
    "av": CKPT_DIR / "artery_vein" / "best_av_model.pth",
    "od_oc": CKPT_DIR / "optic_disc_cup" / "best_od_oc_model.pth",
    "lesion": CKPT_DIR / "lesions" / "best_patch_lesion_model.pth",
}


def test_load_all_four_real_checkpoints_strict():
    for branch, path in CKPTS.items():
        expert = load_expert(branch, path, device="cpu")
        assert expert.branch == branch


def test_predict_output_shapes_restored():
    rgb = np.full((128, 160, 3), 100, dtype=np.uint8)
    rgb[20:110, 30:130] = [180, 120, 80]

    v = load_expert("vessel", CKPTS["vessel"], device="cpu").predict(rgb)
    assert v.prob_map.shape == (128, 160)
    assert v.pred_mask.shape == (128, 160)
    assert set(np.unique(v.pred_mask)).issubset({0, 1})

    av = load_expert("av", CKPTS["av"], device="cpu").predict(rgb)
    assert av.prob_map.shape == (3, 128, 160)
    assert av.pred_mask.shape == (128, 160)
    assert set(np.unique(av.pred_mask)).issubset({0, 1, 2})

    od = load_expert("od_oc", CKPTS["od_oc"], device="cpu").predict(rgb)
    assert od.prob_map.shape == (2, 128, 160)
    assert od.pred_mask.shape == (2, 128, 160)
    assert set(np.unique(od.pred_mask)).issubset({0, 1})

    les = load_expert("lesion", CKPTS["lesion"], device="cpu", base_size=512, stride=512).predict(rgb)
    assert les.prob_map.shape == (4, 128, 160)
    assert les.pred_mask.shape == (4, 128, 160)
    assert set(np.unique(les.pred_mask)).issubset({0, 1})


def test_unknown_branch_raises():
    with pytest.raises(ValueError):
        load_expert("invalid", CKPTS["vessel"], device="cpu")


@pytest.mark.skipif(not EYES_DIR.exists(), reason="Reference eyes repo not configured (set RP01_EYES_REF_DIR)")
def test_wrappers_parity_with_eyes_reference():
    if str(EYES_DIR) not in sys.path:
        sys.path.insert(0, str(EYES_DIR))
    from src.models.unet import load_checkpoint_unet
    from src.models.attention_unet import AttentionUNet
    from src.preprocessing.normalization import letterbox_rgb as ref_lb
    from src.preprocessing.enhancement import ben_graham_equalize as ref_bg
    from src.evaluation.sliding_window import sliding_window_inference as ref_sw

    img_lesav = np.array(Image.open("dataset/LES-AV/images/111.png").convert("RGB"))
    lb_ref, _ = ref_lb(img_lesav, target_size=512)
    x_ref = torch.from_numpy((lb_ref.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0)

    # vessel parity
    m_v = load_checkpoint_unet(str(CKPTS["vessel"]), in_channels=3, num_classes=1, map_location="cpu").eval()
    with torch.no_grad():
        p_ref_v = torch.sigmoid(m_v(x_ref)).squeeze(0).squeeze(0).numpy()
    e_v = load_expert("vessel", CKPTS["vessel"], device="cpu")
    with torch.no_grad():
        p_rp_v = torch.sigmoid(e_v.model(e_v._preprocess(img_lesav)[0])).squeeze(0).squeeze(0).numpy()
    assert np.allclose(p_rp_v, p_ref_v, atol=1e-4)

    # av parity
    m_av = load_checkpoint_unet(str(CKPTS["av"]), in_channels=3, num_classes=3, map_location="cpu").eval()
    with torch.no_grad():
        p_ref_av = torch.softmax(m_av(x_ref), dim=1).squeeze(0).numpy()
    e_av = load_expert("av", CKPTS["av"], device="cpu")
    with torch.no_grad():
        p_rp_av = torch.softmax(e_av.model(e_av._preprocess(img_lesav)[0]), dim=1).squeeze(0).numpy()
    assert np.allclose(p_rp_av, p_ref_av, atol=1e-4)

    # od_oc parity (GroupNorm)
    m_od = load_checkpoint_unet(str(CKPTS["od_oc"]), in_channels=3, num_classes=2, map_location="cpu").eval()
    with torch.no_grad():
        p_ref_od = torch.sigmoid(m_od(x_ref)).squeeze(0).numpy()
    e_od = load_expert("od_oc", CKPTS["od_oc"], device="cpu")
    with torch.no_grad():
        p_rp_od = torch.sigmoid(e_od.model(e_od._preprocess(img_lesav)[0])).squeeze(0).numpy()
    assert np.allclose(p_rp_od, p_ref_od, atol=1e-4)

    # lesion parity (base_size=512, stride=512 on real IDRiD test image)
    img_idrid = np.array(
        Image.open("dataset/idrid/A. Segmentation/1. Original Images/b. Testing Set/IDRiD_55.jpg").convert("RGB")
    )
    import cv2
    lb_id, _ = ref_lb(img_idrid, target_size=512)
    fov_id = (cv2.cvtColor(lb_id, cv2.COLOR_RGB2GRAY) > 10).astype(np.uint8)
    eq_id = ref_bg(lb_id, sigma=30.0, fov_mask=fov_id)
    x_id = torch.from_numpy(eq_id.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    m_les = AttentionUNet(in_channels=3, num_classes=4).eval()
    m_les.load_state_dict(torch.load(str(CKPTS["lesion"]), map_location="cpu", weights_only=False))
    p_ref_les = ref_sw(m_les, x_id, patch_size=512, stride=512, batch_size=4, device=torch.device("cpu"))[0].numpy()

    e_les = load_expert("lesion", CKPTS["lesion"], device="cpu", base_size=512, stride=512)
    x_rp, _, _ = e_les._preprocess(img_idrid)
    from rp01.experts.architectures import sliding_window_inference as rp_sw
    p_rp_les = rp_sw(e_les.model, x_rp, patch_size=512, stride=512, batch_size=4, device=torch.device("cpu"))[0].numpy()
    assert np.allclose(p_rp_les, p_ref_les, atol=1e-4)
