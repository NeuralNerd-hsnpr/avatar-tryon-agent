"""Image generators behind small interfaces.

LeffaTryOn         free `franciszzj/Leffa` virtual try-on, DressCode checkpoint (SD 1.5 inpainting backbone)
SDXLScene          free `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`: new background, person composited back
SimulatedTryOn     DEMO ONLY (CPU). Same inputs and parameters, with the defects real try-on models show:
                   colour drift, lost pattern / print detail, hems cut at the wrong place when the garment
                   category is wrong, bleeding onto the background, rare face artefacts.
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab

from .types import ModelPhoto, Product


class TryOn(Protocol):
    name: str

    def tryon(self, model: ModelPhoto, product: Product, category: str, seed: int,
              steps: int, guidance: float) -> np.ndarray: ...


class SceneGen(Protocol):
    def background(self, img: np.ndarray, person: np.ndarray, prompt: str, seed: int) -> np.ndarray: ...


def composite(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray, feather: float = 2.0) -> np.ndarray:
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), feather)[..., None]
    return (fg * a + bg * (1 - a)).astype(np.uint8)


# ---------- real: Leffa ------------------------------------------------------------------------


class LeffaTryOn:
    """Wraps the Leffa code base (github.com/franciszzj/Leffa) and its checkpoints from the HF Hub.

    Uses the DressCode checkpoint, which handles all three categories (upper_body, lower_body, dresses).
    The try-on mask comes from Leffa's human parsing + OpenPose, the pose condition from DensePose.
    """

    name = "leffa-dresscode"
    CKPTS = ["stable-diffusion-inpainting/*", "virtual_tryon_dc.pth", "densepose/*", "humanparsing/*", "openpose/*"]

    def __init__(self, leffa_dir: str = "Leffa", ckpt_dir: str | None = None):
        from huggingface_hub import snapshot_download

        root = Path(leffa_dir).resolve()
        sys.path[:0] = [str(root), str(root / "3rdparty")]
        from leffa.inference import LeffaInference
        from leffa.model import LeffaModel
        from leffa.transform import LeffaTransform
        from leffa_utils.densepose_predictor import DensePosePredictor
        from leffa_utils.utils import get_agnostic_mask_dc, resize_and_center
        from preprocess.humanparsing.run_parsing import Parsing
        from preprocess.openpose.run_openpose import OpenPose

        ck = Path(snapshot_download("franciszzj/Leffa", local_dir=ckpt_dir or str(root / "ckpts"),
                                    allow_patterns=self.CKPTS))
        self.resize, self.agnostic = resize_and_center, get_agnostic_mask_dc
        self.transform = LeffaTransform()
        self.parsing = Parsing(atr_path=str(ck / "humanparsing/parsing_atr.onnx"),
                               lip_path=str(ck / "humanparsing/parsing_lip.onnx"))
        self.openpose = OpenPose(body_model_path=str(ck / "openpose/body_pose_model.pth"))
        self.densepose = DensePosePredictor(config_path=str(ck / "densepose/densepose_rcnn_R_50_FPN_s1x.yaml"),
                                            weights_path=str(ck / "densepose/model_final_162be9.pkl"))
        model = LeffaModel(pretrained_model_name_or_path=str(ck / "stable-diffusion-inpainting"),
                           pretrained_model=str(ck / "virtual_tryon_dc.pth"), dtype="float16")
        self.infer = LeffaInference(model=model)

    def tryon(self, model: ModelPhoto, product: Product, category: str, seed: int,
              steps: int, guidance: float) -> np.ndarray:
        from PIL import Image

        src = self.resize(Image.fromarray(model.image), 768, 1024).convert("RGB")
        ref = self.resize(Image.fromarray(product.image), 768, 1024)
        small = src.resize((384, 512))
        parse, _ = self.parsing(small)
        mask = self.agnostic(parse, self.openpose(small), category).resize((768, 1024))
        iuv = self.densepose.predict_iuv(np.array(src))
        dp = Image.fromarray(np.concatenate([iuv[:, :, 0:1]] * 3, axis=-1))
        data = self.transform({"src_image": [src], "ref_image": [ref], "mask": [mask], "densepose": [dp]})
        out = self.infer(data, ref_acceleration=False, num_inference_steps=steps, guidance_scale=guidance,
                         seed=int(seed), repaint=False)
        gen = np.array(out["generated_image"][0].convert("RGB"))
        return cv2.resize(gen, model.image.shape[1::-1], interpolation=cv2.INTER_AREA)


# ---------- real: SDXL scene inpainting --------------------------------------------------------


class SDXLScene:
    def __init__(self, cfg: dict[str, Any]):
        import torch
        from diffusers import AutoPipelineForInpainting

        self.cfg, self.torch = cfg, torch
        self.pipe = AutoPipelineForInpainting.from_pretrained(cfg["models"]["scene_inpaint"],
                                                              torch_dtype=torch.float16, variant="fp16")
        self.pipe.enable_model_cpu_offload()

    def background(self, img: np.ndarray, person: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        from PIL import Image

        s = self.cfg["scene"]
        keep = cv2.dilate(person.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        h, w = img.shape[:2]
        out = self.pipe(prompt=prompt, negative_prompt=s["negative"], image=Image.fromarray(img).resize((768, 1024)),
                        mask_image=Image.fromarray((~keep).astype(np.uint8) * 255).resize((768, 1024)),
                        num_inference_steps=s["steps"], guidance_scale=s["guidance"], strength=s["strength"],
                        generator=self.torch.Generator("cpu").manual_seed(int(seed))).images[0]
        bg = cv2.resize(np.array(out.convert("RGB")), (w, h), interpolation=cv2.INTER_AREA)
        return composite(img, bg, keep)       # the model and garment pixels are never regenerated


# ---------- demo: simulated try-on -------------------------------------------------------------


def _lab_shift(px: np.ndarray, shift: np.ndarray) -> np.ndarray:
    lab = rgb2lab(px[None].astype(np.float64) / 255.0)[0] + shift
    return np.clip(lab2rgb(lab[None])[0] * 255, 0, 255).astype(np.uint8)


class SimulatedTryOn:
    name = "simulated"

    def __init__(self) -> None:
        self.last: dict[str, Any] = {}   # defects injected in the last call: ground truth for calibration demos

    def tryon(self, model: ModelPhoto, product: Product, category: str, seed: int,
              steps: int, guidance: float) -> np.ndarray:
        from . import synth as S
        from .preprocess import bbox, profile_product

        rng = np.random.default_rng([int(seed), zlib.crc32(product.sku.encode()), int(steps), int(guidance * 10)])
        prof = profile_product(product)
        true_cat = product.meta.get("true_category", prof.category)
        true_len = product.meta.get("true_length", prof.length_class)
        hem_true = S.body_y(S.hem_target(true_len))

        # the try-on mask for the requested category decides where the garment can go
        if category == "lower_body":
            top, hem = S.HIP_Y - 6, hem_true
        elif category == "upper_body":
            top, hem = S.SHOULDER_Y, min(hem_true, S.HIP_Y + 4)
        else:
            top, hem = S.SHOULDER_Y, hem_true
        if true_cat == "lower_body":
            top = max(top, S.HIP_Y - 6)
        hem = max(hem, top + 20)

        x0, x1 = S.TORSO_X[0] - 4, S.TORSO_X[1] + 4
        flare = 0 if hem <= S.HIP_Y + 6 else int(0.25 * (hem - S.HIP_Y))
        mid = min(max(S.HIP_Y, top + 1), hem)
        poly = np.array([[x0, top], [x1, top], [x1, mid], [x1 + flare, hem], [x0 - flare, hem], [x0, mid]], np.int32)
        region = np.zeros(model.image.shape[:2], np.uint8)
        cv2.fillPoly(region, [poly], 1)
        if true_cat != "lower_body" and category != "lower_body":       # sleeves
            cv2.rectangle(region, (S.TORSO_X[0] - 14, S.SHOULDER_Y + 2), (S.TORSO_X[0], S.SHOULDER_Y + 34), 1, -1)
            cv2.rectangle(region, (S.TORSO_X[1], S.SHOULDER_Y + 2), (S.TORSO_X[1] + 14, S.SHOULDER_Y + 34), 1, -1)
        region = region.astype(bool)

        # texture: the product crop, cut at the same fraction of its length as the hem we can reach
        px0, py0, px1, py1 = bbox(prof.mask)
        frac = np.clip((hem - top) / max(hem_true - top, 1), 0.2, 1.0)
        cut = py0 + max(4, int((py1 - py0) * frac))
        crop, cmask = product.image[py0:cut, px0:px1], prof.mask[py0:cut, px0:px1].astype(np.uint8)
        rx0, ry0, rx1, ry1 = bbox(region)
        tex = cv2.resize(crop, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_LINEAR)
        tmask = cv2.resize(cmask, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_NEAREST).astype(bool)
        region[ry0:ry1, rx0:rx1] &= tmask             # paint garment pixels only, never the flat-lay background

        sigma = 0.4 if steps >= 50 else (2.4 if rng.random() < 0.3 else 0.7)       # lost detail
        self.last = {"blur_sigma": sigma}
        tex = cv2.GaussianBlur(tex, (0, 0), sigma)
        out = model.image.copy()
        sub = region[ry0:ry1, rx0:rx1]
        patch = out[ry0:ry1, rx0:rx1]
        patch[sub] = tex[sub]

        drift = rng.normal(0, 1.2 if guidance >= 3 else 1.8, 3)                      # colour drift
        if rng.random() < 0.3:
            v = rng.normal(0, 1, 3)
            drift += v / np.linalg.norm(v) * rng.uniform(7, 11)
        before = rgb2lab(out[region][None].astype(np.float64) / 255.0)[0].mean(0)
        out[region] = _lab_shift(out[region], drift)
        after = rgb2lab(out[region][None].astype(np.float64) / 255.0)[0].mean(0)
        self.last["colour_drift"] = float(np.linalg.norm(drift))
        self.last["colour_de_true"] = float(deltaE_ciede2000(before[None, None], after[None, None])[0, 0])

        self.last["bleed"] = bool(rng.random() < 0.07)                                # bleed onto background
        if self.last["bleed"]:
            wide = cv2.dilate(region.astype(np.uint8), np.ones((3, 81), np.uint8)).astype(bool) & ~region
            out[wide] = out[region].mean(0).astype(np.uint8)
        self.last["face_artefact"] = bool(rng.random() < 0.04)
        if self.last["face_artefact"]:                                                # face artefact
            f = S.HEAD
            sl = (slice(f[1] - f[2], f[1] + f[2]), slice(f[0] - f[2], f[0] + f[2]))
            out[sl] = cv2.GaussianBlur(out[sl], (0, 0), 3)
        return out


class SimScene:
    def background(self, img: np.ndarray, person: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        rng = np.random.default_rng(zlib.crc32(prompt.encode()))
        c0, c1 = rng.integers(150, 250, 3), rng.integers(80, 200, 3)
        t = np.linspace(0, 1, img.shape[0])[:, None, None]
        bg = np.broadcast_to((c0 * (1 - t) + c1 * t), img.shape).astype(np.uint8)
        return composite(img, bg, person, 0.8)        # exact masks in the demo; real segmentation keeps a margin
