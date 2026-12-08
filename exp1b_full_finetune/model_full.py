"""Full fine-tuning counterpart of exp1_gap_regularisation/model.py:CLIPLoRA.

Same interface (encode_images / encode_texts / teacher_embeddings / trainable_parameters / logit_scale /
processor / save_lora / load_lora), so Experiment 1's train.py and evaluate.py run unchanged.
Differences from LoRA:
* every weight of both towers and both projections is trainable (151,277,312 params); logit_scale stays frozen at 100;
* the KL-geometry teacher is a separate frozen copy of zero-shot CLIP (LoRA got it for free by disabling adapters),
  created only when a teacher is first needed;
* checkpoints are the full CLIP state dict in fp16 (~300 MB), written to full_best.pt next to where LoRA wrote lora_best.pt.
"""
import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
EXPECTED_TRAINABLE = 151_277_312


def _full_path(path):
    return os.path.join(os.path.dirname(path), "full_best.pt")


class CLIPFull(nn.Module):
    def __init__(self, model_name=MODEL_NAME, amp=True):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        for p in self.clip.parameters():
            p.requires_grad_(True)
        self.clip.logit_scale.requires_grad_(False)
        n_train = sum(p.numel() for p in self.clip.parameters() if p.requires_grad)
        assert n_train == EXPECTED_TRAINABLE, f"trainable params {n_train} != {EXPECTED_TRAINABLE}"
        self._teacher = None          # list wrapper keeps it out of .parameters() / state_dict()
        self.amp = amp

    @property
    def logit_scale(self):
        return self.clip.logit_scale.exp().item()

    def trainable_parameters(self):
        return [p for p in self.clip.parameters() if p.requires_grad]

    def _autocast(self, device):
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.amp and device.type == "cuda")

    def _get_teacher(self, device):
        if self._teacher is None:
            t = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
            for p in t.parameters():
                p.requires_grad_(False)
            self._teacher = [t]
        return self._teacher[0]

    def _towers(self, teacher, device):
        return self._get_teacher(device) if teacher else self.clip

    def encode_images(self, pixel_values, teacher=False):
        m = self._towers(teacher, pixel_values.device)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not teacher), self._autocast(pixel_values.device):
            out = m.vision_model(pixel_values=pixel_values)
            feats = m.visual_projection(out.pooler_output)
        return F.normalize(feats.float(), dim=-1)

    def encode_texts(self, input_ids, attention_mask, teacher=False):
        m = self._towers(teacher, input_ids.device)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not teacher), self._autocast(input_ids.device):
            out = m.text_model(input_ids=input_ids, attention_mask=attention_mask)
            feats = m.text_projection(out.pooler_output)
        return F.normalize(feats.float(), dim=-1)

    @torch.no_grad()
    def teacher_embeddings(self, pixel_values, input_ids, attention_mask):
        return (self.encode_images(pixel_values, teacher=True),
                self.encode_texts(input_ids, attention_mask, teacher=True))

    def save_lora(self, path):   # name kept for interface compatibility; saves the full model
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in self.clip.state_dict().items()},
                   _full_path(path))

    def load_lora(self, path):
        sd = torch.load(_full_path(path), map_location="cpu")
        res = self.clip.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        assert not res.missing_keys and not res.unexpected_keys, res
