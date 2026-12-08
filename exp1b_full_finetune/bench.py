"""Compute cost of one training step, LoRA vs full fine-tuning, on a fixed GPU batch (no data loading).
Writes results/bench.json. Measures: ms/step, peak GPU memory, trainable params, checkpoint size."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp1_gap_regularisation"))
import torch
from common import get_device, seed_all
from losses import total_loss
from model import CLIPLoRA
from model_full import CLIPFull

dev = get_device(); seed_all(0)
BS, WARM, STEPS = 256, 10, 40


def run(cls, lr, geo):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = cls().to(dev); m.train()
    params = m.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    px = torch.randn(BS, 3, 224, 224, device=dev)
    ids = torch.randint(1, 49000, (BS, 20), device=dev); ids[:, 0] = 49406; ids[:, -1] = 49407
    mask = torch.ones_like(ids)
    for i in range(WARM + STEPS):
        if i == WARM: torch.cuda.synchronize(); t0 = time.perf_counter()
        It = Tt = None
        if geo: It, Tt = m.teacher_embeddings(px, ids, mask)
        I, T = m.encode_images(px), m.encode_texts(ids, mask)
        loss, _ = total_loss(I, T, It, Tt, s=100.0, align="swd", lambda_align=0.1, lambda_geo=0.3 if geo else 0.0,
                             tau=0.05, n_dirs=256)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update()
    torch.cuda.synchronize()
    ms = 1e3 * (time.perf_counter() - t0) / STEPS
    path = f"/tmp/claude-1400544628/s/277668637595/scratchpad/ckpt_{cls.__name__}/lora_best.pt"
    os.makedirs(os.path.dirname(path), exist_ok=True); m.save_lora(path)
    ck = sum(os.path.getsize(os.path.join(os.path.dirname(path), f)) for f in os.listdir(os.path.dirname(path)))
    r = {"mode": cls.__name__, "kl_geo_teacher": geo, "ms_per_step": ms, "steps_per_epoch": 156,
         "compute_s_per_epoch": ms * 156 / 1e3, "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
         "trainable_params": sum(p.numel() for p in params), "checkpoint_mb": ck / 1e6}
    print(r, flush=True)
    del m, opt; torch.cuda.empty_cache()
    return r


if __name__ == "__main__":
    R = [run(CLIPLoRA, 2e-4, False), run(CLIPFull, 1e-5, False), run(CLIPLoRA, 2e-4, True), run(CLIPFull, 1e-5, True)]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(R, open(os.path.join(HERE, "results", "bench.json"), "w"), indent=2)
