"""Step 2: CLIP ViT-B/32 with LoRA on q_proj/v_proj in both towers. Teacher = same model with adapters disabled."""
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
EXPECTED_TRAINABLE = 1_966_080


class CLIPLoRA(nn.Module):
    def __init__(self, model_name=MODEL_NAME, r=32, alpha=64, dropout=0.05, amp=True):
        super().__init__()
        clip = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        for p in clip.parameters():
            p.requires_grad_(False)  # includes logit_scale
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                         target_modules=["q_proj", "v_proj"], bias="none")
        self.peft = get_peft_model(clip, cfg)
        n_train = sum(p.numel() for p in self.peft.parameters() if p.requires_grad)
        assert n_train == EXPECTED_TRAINABLE, f"trainable params {n_train} != {EXPECTED_TRAINABLE}"
        assert not self.clip.logit_scale.requires_grad
        self.amp = amp

    @property
    def clip(self):
        return self.peft.base_model.model

    @property
    def logit_scale(self):
        return self.clip.logit_scale.exp().item()

    def trainable_parameters(self):
        return [p for p in self.peft.parameters() if p.requires_grad]

    def _autocast(self, device):
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.amp and device.type == "cuda")

    def encode_images(self, pixel_values, teacher=False):
        ctx = self.peft.disable_adapter() if teacher else nullcontext()
        with ctx, self._autocast(pixel_values.device):
            out = self.clip.vision_model(pixel_values=pixel_values)
            feats = self.clip.visual_projection(out.pooler_output)
        return F.normalize(feats.float(), dim=-1)

    def encode_texts(self, input_ids, attention_mask, teacher=False):
        ctx = self.peft.disable_adapter() if teacher else nullcontext()
        with ctx, self._autocast(input_ids.device):
            out = self.clip.text_model(input_ids=input_ids, attention_mask=attention_mask)
            feats = self.clip.text_projection(out.pooler_output)
        return F.normalize(feats.float(), dim=-1)

    @torch.no_grad()
    def teacher_embeddings(self, pixel_values, input_ids, attention_mask):
        return (self.encode_images(pixel_values, teacher=True),
                self.encode_texts(input_ids, attention_mask, teacher=True))

    def save_lora(self, path):
        torch.save(get_peft_model_state_dict(self.peft), path)

    def load_lora(self, path):
        sd = torch.load(path, map_location="cpu")
        res = set_peft_model_state_dict(self.peft, sd)
        unexpected = getattr(res, "unexpected_keys", [])
        assert not unexpected, f"unexpected LoRA keys: {unexpected[:5]}"
