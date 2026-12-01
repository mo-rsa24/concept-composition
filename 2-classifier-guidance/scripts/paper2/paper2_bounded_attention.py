#!/usr/bin/env python3
"""P2-l: Bounded Attention (Dahary, Patashnik, Aberman, Cohen-Or, ECCV 2024, arXiv 2403.16990) on SDXL, alone and
inside CO3, on the 48 CO3 test pictures (16 look-alike pairs, seeds 13001 to 13003).

The method's code is the authors' release, cloned at a pinned commit (BA_DIR, BA_COMMIT, MIT licence) and imported,
never edited. Its two extra packages (nltk 3.8.1, torch-kmeans 0.2.0, the versions its requirements.txt pins) sit in
BA_DEPS, outside the `co3` environment. CO3's snapshot and every other Paper 2 script are imported, never edited.

What Bounded Attention does, from its bounded_attention.py and pipeline_stable_diffusion_xl_opt.py:
  1. masking, every attention layer, every step: in cross-attention each subject's tokens are seen only by pixels
     inside that subject's region; in self-attention a pixel of one subject never sees another subject's pixels.
  2. guidance, steps 0 to 14: up to 5 gradient steps per step on the latent, on a loss that pulls each subject's
     attention (layers 70 to 81, up_blocks.0 at 32 by 32) into its box.
  3. refinement, from step 15, every 5 steps: the regions become clusters of the mean self-attention maps.
All three need one box per subject; the release has no box-free mode. The boxes here are fixed and the same for every
pair, one in each half of the picture (BOXES): 80% of the half's width, centred, over the lower 60% of the height. Boxes
filling the halves (x 0.02 to 0.48 and 0.52 to 0.98, y 0.15 to 0.95) leave almost no shared background, so each
subject's self-attention is walled off from the other's half: Bounded Attention alone drew panelled collages with hard
seams on 5 of 6 pictures with them (paper2-bounded-attention/smoke/ba, and boxes-check-sheet.png on tuning seed 12001). Boxes
covering the whole picture would also zero the guidance loss (its iou is foreground / (foreground + 2 * background)).
The first asked species goes on the left.

Modes (each in its own process, one output folder each, a picture per pair and seed):

  ba        Bounded Attention alone, as its SDXL pipeline runs it: DDIM with the scheduler it builds, 50 steps,
            classifier-free guidance 7.5, negative embeddings all zero, the prompt's pooled vector replaced by that of
            "a realistic photo of an empty background" (its released encode_prompt does this), run_xl.py's defaults.
  co3ba     CO3 at its released settings with Bounded Attention inside its U-Net calls. CO3 calls the U-Net with a
            batch of 4 rows (empty prompt, joint prompt, first species, second species) 10 or 5 times at each of its
            first 6 steps (its corrector), then with a batch of 2 rows (empty prompt, joint prompt) once per step.
            BOUNDED: the joint-prompt row and the empty-prompt row of every call. Cross-attention masks act on the
            joint-prompt row only (Bounded Attention gives the unconditional row a zero mask); self-attention masks act
            on both rows, as Bounded Attention does for its unconditional and conditional rows. NOT BOUNDED: the two
            single-species rows of the corrector, which hold one subject each and whose tokens are not the joint
            prompt's. The guidance runs on (empty, joint) at CO3's own embeddings before each of steps 0 to 14, where
            Bounded Attention's pipeline runs it (first thing in the step; CO3's corrector, then CO3's step, follow).
            The joint row's pooled vector is swapped as in `ba` (--pooled prompt keeps CO3's own).
  co3plain  CO3 through this file's attention processor with no bounding: the processor check. Its pictures should
            match CO3's own row (xformers there, PyTorch attention here) to within kernel noise.

Every picture starts from the CO3 row's noise for its seed (co3_common.start_noise after seed_everything(seed)), runs
1024 by 1024 at 50 steps, and is decoded by CO3's own decode (paper2_identity_dial.finish_by_model), so the rows are
matched pictures that differ only in the sampler.

    python paper2_bounded_attention.py draw --mode co3ba --pairs-file test-pairs.txt --seeds 13001:13004 --out <dir>
    python paper2_bounded_attention.py sheet --rows <co3 dir> <ba dir> <co3ba dir> --out sheet.png
    python paper2_bounded_attention.py lists --sheet <blind dir> --agents 4 --calls-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "method_search"))

BA_DIR = Path("/datasets/mmolefe/poe_repair_min/third_party/bounded-attention")
BA_COMMIT = "aeb6580e2f203f5f78e532b9c97f103219849e5c"
BA_DEPS = Path("/datasets/mmolefe/poe_repair_min/third_party/ba-pydeps")

BOXES = ((0.05, 0.3, 0.45, 0.9), (0.55, 0.3, 0.95, 0.9))   # x0, y0, x1, y1; 0,0 is the top left
# run_xl.py's run() defaults and the layers it passes (list(range(70, 82)) for both losses)
BA_SETTINGS = dict(init_step_size=18, final_step_size=5, first_refinement_step=15, num_clusters_per_subject=3,
                   cross_loss_scale=1.5, self_loss_scale=0.5, classifier_free_guidance_scale=7.5, num_gd_iterations=5,
                   loss_threshold=0.2, num_guidance_steps=15, loss_layers=list(range(70, 82)))
BA_STEPS = 50                     # its pipeline's default num_inference_steps, and CO3's n_timesteps
BACKGROUND_POOLED_PROMPT = "a realistic photo of an empty background"
N_ATTENTION_LAYERS = 140          # SDXL: 70 transformer blocks, attn1 and attn2 each


def ba_modules():
    """The authors' code, at the pinned commit, with its two extra packages."""
    head = subprocess.run(["git", "-C", str(BA_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != BA_COMMIT:
        raise SystemExit(f"{BA_DIR} is at {head or 'nothing'}, not the recorded {BA_COMMIT}")
    for p in (str(BA_DEPS), str(BA_DIR)):
        if p not in sys.path:
            sys.path.append(p)
    import bounded_attention
    import injection_utils
    return bounded_attention, injection_utils


class StopForward(Exception):
    """Raised past the last loss layer during a guidance pass: the loss reads only layers 70 to 81, so the rest of the
    U-Net cannot change the gradient, and stopping there saves its time and memory."""


def make_editor(prompt: str, tokens: dict, ba, boxes=BOXES):
    bounded_attention, injection_utils = ba
    s = BA_SETTINGS

    class Bounded(bounded_attention.BoundedAttention):
        """The release's BoundedAttention. Layers whose maps it reads (70 to 81) take its own explicit path; every
        other layer takes its own fused path (AttentionBase.forward, the path it uses above max_resolution) with the
        same masks, so the arithmetic is the same and the 64 by 64 layers fit in memory with gradients."""

        def forward(self, q, k, v, is_cross, place_in_unet, num_heads, **kwargs):
            last = max(self.cross_loss_layers | self.self_loss_layers)
            if self.optimized and self.cur_att_layer > last:
                raise StopForward
            maps = self.cross_loss_layers | self.self_loss_layers | self.cross_mask_layers | self.self_mask_layers
            if self.cur_att_layer in maps:
                # plain fp16 as in the release; under CO3's autocast its softmax would run in fp32, doubling the saved maps
                # and the k-means distances of the mask refinement (which then does not fit a 12 GB card)
                with torch.autocast(device_type="cuda", enabled=False):
                    return super().forward(q.half(), k.half(), v.half(), is_cross, place_in_unet, num_heads, **kwargs)
            b = q.size(0) // num_heads
            if is_cross:
                masks = self._hide_other_subjects_from_tokens(b // 2, q.size(1), k.size(1), q.dtype, q.device)
            else:
                masks = self._hide_other_subjects_from_subjects(b // 2, q.size(1), q.dtype, q.device)
            return injection_utils.AttentionBase.forward(self, q, k, v, is_cross, place_in_unet, num_heads, mask=masks)

    editor = Bounded(
        [list(b) for b in boxes], [prompt], tokens["subjects"], s["loss_layers"], s["loss_layers"],
        filter_token_indices=tokens["filter"], eos_token_index=tokens["eos"],
        leading_token_indices=tokens["leading"],
        cross_loss_coef=s["cross_loss_scale"], self_loss_coef=s["self_loss_scale"],
        max_guidance_iter=s["num_guidance_steps"], max_guidance_iter_per_step=s["num_gd_iterations"],
        start_step_size=s["init_step_size"], end_step_size=s["final_step_size"],
        loss_stopping_value=s["loss_threshold"], min_clustering_step=s["first_refinement_step"],
        num_clusters_per_box=s["num_clusters_per_subject"])
    editor.num_att_layers = N_ATTENTION_LAYERS
    return editor


def subject_tokens(tokenizer, a: str, b: str) -> dict:
    """Token positions (1 is the first word piece, 0 is the start token) of each subject's name without its article,
    the articles and "and" to filter, each subject's last piece as its leading token, and the end token."""
    from paper2_common import with_article
    words_a, words_b = with_article(a).split(), with_article(b).split()
    prompt = " ".join(words_a + ["and"] + words_b)
    pieces, owner = [], []
    for role, words in (("a", words_a), ("and", ["and"]), ("b", words_b)):
        for j, w in enumerate(words):
            for p in tokenizer.tokenize(w):
                pieces.append(p)
                owner.append(role if (role == "and" or j > 0) else role + "-article")
    whole = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt), skip_special_tokens=True)
    if whole != pieces:
        raise SystemExit(f"word-by-word pieces {pieces} differ from the prompt's {whole}")
    idx = {r: [i + 1 for i, o in enumerate(owner) if o == r] for r in ("a", "b", "and", "a-article", "b-article")}
    subjects = [idx["a"], idx["b"]]
    return {"prompt": prompt, "pieces": pieces, "subjects": subjects, "leading": [s[-1] for s in subjects],
            "filter": sorted(idx["a-article"] + idx["b-article"] + idx["and"]), "eos": len(pieces) + 1}


class Router:
    """Which rows of each U-Net call go through Bounded Attention. `editor` None means no bounding at all."""

    def __init__(self):
        self.editor = None
        self.step = 0
        self.calls = {}           # batch size -> number of U-Net calls, for the record
        self.counter = 0          # attention layers run so far in the current U-Net call
        self.boxes = BOXES
        self.checkpoint = False   # recompute activations in the guidance's backward pass (cards under 20 GB)

    def bounded_rows(self, batch: int) -> int:
        """Bounded rows are always the first rows: (empty prompt, joint prompt) in both CO3 calls and in the
        Bounded Attention pipeline's (negative, prompt) call."""
        if batch in (2, 4):
            return 2
        raise SystemExit(f"a U-Net call with {batch} rows: this file knows only CO3's 2 and 4 and the pipeline's 2")


def _sdpa(q, k, v, heads):
    b, n, _ = q.shape
    q, k, v = (t.reshape(b, -1, heads, t.shape[-1] // heads).transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(b, n, -1)


class BoundedProcessor:
    """A diffusers attention processor for SDXL's transformer-block attention (3-D input, no group norm, no residual,
    no output rescale: what AttnProcessor2_0 does for these layers, checked by the co3plain mode)."""

    def __init__(self, router: Router, place: str, index: int):
        self.router, self.place, self.index = router, place, index

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        if attention_mask is not None or hidden_states.ndim != 3 or attn.residual_connection:
            raise SystemExit("an attention call this processor was not written for")
        is_cross = encoder_hidden_states is not None
        ctx = encoder_hidden_states if is_cross else hidden_states
        q, k, v = attn.to_q(hidden_states), attn.to_k(ctx), attn.to_v(ctx)
        h, batch = attn.heads, q.shape[0]
        router = self.router
        if not torch.is_grad_enabled():   # a plain forward runs the layers in order: the fixed index must match it
            if router.counter != self.index:
                raise SystemExit(f"attention layer {self.index} ran as call {router.counter} of this U-Net call")
        router.counter += 1
        editor = router.editor
        if editor is None:
            out = _sdpa(q, k, v, h)
        else:
            nb = router.bounded_rows(batch)
            split = lambda t: t[:nb].reshape(nb, t.shape[1], h, -1).transpose(1, 2).reshape(nb * h, t.shape[1], -1)
            # the release's AttentionBase.__call__ counts layers as they run; a checkpointed block runs its layers again
            # in the backward pass, so the layer index is fixed here instead (the same number the counter gives in order)
            editor.cur_att_layer = self.index
            bounded = editor.forward(split(q), split(k), split(v), is_cross, self.place, h, scale=attn.scale, mask=None)
            out = bounded if nb == batch else torch.cat([bounded, _sdpa(q[nb:], k[nb:], v[nb:], h)])
        out = attn.to_out[1](attn.to_out[0](out))
        return out / attn.rescale_output_factor


def install(unet, router: Router) -> int:
    names = list(unet.attn_processors)
    if len(names) != N_ATTENTION_LAYERS:
        raise SystemExit(f"{len(names)} attention layers, not SDXL's {N_ATTENTION_LAYERS}")

    def run_order(name):   # down, then mid, then up; inside: block, attention, transformer block, attn1 before attn2
        group = {"down_blocks": 0, "mid_block": 1, "up_blocks": 2}[name.split(".")[0]]
        return (group, *[int(x) for x in name.split(".") if x.isdigit()], name.split(".")[-2])
    order = sorted(names, key=run_order)
    procs = {}
    for index, name in enumerate(order):
        place = "down" if name.startswith("down") else "mid" if name.startswith("mid") else "up"
        procs[name] = BoundedProcessor(router, place, index)
    unet.set_attn_processor(procs)

    def before_call(module, args, kwargs):
        x = args[0] if args else kwargs["sample"]
        router.calls[x.shape[0]] = router.calls.get(x.shape[0], 0) + 1
        router.counter = 0
        if router.editor is not None:          # every U-Net call is one pass over the 140 layers at the sampler's step
            router.editor.cur_att_layer = 0
            router.editor.cur_step = router.step
            router.editor.before_step()        # what AttentionBase.__call__ does at layer 0
    unet.register_forward_pre_hook(before_call, with_kwargs=True)
    return len(procs)


# ---------------------------------------------------------------- the model and the two samplers

def load_co3(out: Path):
    from paper2_co3_patch import use_pytorch_attention_if_no_xformers
    attention = use_pytorch_attention_if_no_xformers()
    import co3_common
    parser = co3_common.load_parser()
    model, config = co3_common.load("a cat and a dog", parser, out / "_config")
    model.unet.requires_grad_(False)
    # The two text encoders (about 1.6 GB in fp16) wait on the CPU and come to the card only while encoding, so the
    # guidance's backward pass fits a 12 GB card; the encoding itself still runs on the card, so nothing changes.
    encode = model.get_text_embeds
    device = model.unet.device

    def get_text_embeds_on_card(*args, **kwargs):
        model.text_encoder.to(device)
        model.text_encoder_2.to(device)
        try:
            return encode(*args, **kwargs)
        finally:
            model.text_encoder.to("cpu")
            model.text_encoder_2.to("cpu")
            torch.cuda.empty_cache()
    model.get_text_embeds = get_text_embeds_on_card
    model.text_encoder.to("cpu")
    model.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()
    return SimpleNamespace(model=model, config=config, parser=parser, co3=co3_common, attention=attention)


def background_pooled(model) -> torch.Tensor:
    _, pool = model.get_text_embeds([BACKGROUND_POOLED_PROMPT], [""])
    return pool[1:2]


def guide(router, unet, x, i, t, seq2, pool2, time_ids2):
    """Bounded Attention's guidance at step i on (row 0, row 1) = (seq2[0], seq2[1]); the latent comes back moved."""
    editor = router.editor
    if editor is None or i >= editor.max_guidance_iter:
        return x

    def forward_pass(inp):
        # plain fp16 with no autocast, as the release's pipeline runs its U-Net (autocast would also keep fp32 copies of
        # softmax and group-norm outputs for the backward pass)
        try:
            unet(inp, t, encoder_hidden_states=seq2, added_cond_kwargs={"text_embeds": pool2, "time_ids": time_ids2})
        except StopForward:
            pass
    if router.checkpoint:      # diffusers checkpoints each transformer block and resnet only in training mode
        unet.enable_gradient_checkpointing()
        unet.train()
    try:
        return editor.update_loss(forward_pass, x, i).detach()
    finally:
        if router.checkpoint:
            unet.eval()
            unet.disable_gradient_checkpointing()


def draw_one(env, mode: str, a: str, b: str, seed: int, ba, router: Router, pooled: str, guidance: bool):
    from composers.utils_custom import seed_everything
    from paper2_common import with_article
    from paper2_identity_dial import finish_by_model
    model, config, co3 = env.model, env.config, env.co3
    prompt = f"{with_article(a)} and {with_article(b)}"
    n_concepts = co3.set_prompt(model, config, prompt, env.parser)
    tokens = subject_tokens(model.tokenizer, a, b)
    if tokens["prompt"] != prompt:
        raise SystemExit(f"{tokens['prompt']!r} is not {prompt!r}")
    seed_everything(seed)
    x = co3.start_noise(model, seed)
    record = {"pair": f"{a}|{b}", "seed": seed, "prompt": prompt, "concepts": n_concepts, "tokens": tokens}
    router.calls = {}
    router.editor = make_editor(prompt, tokens, ba, router.boxes) if mode != "co3plain" else None
    if router.editor is not None:
        router.editor.model = SimpleNamespace(tokenizer=model.tokenizer)
    bg = background_pooled(model) if pooled == "background" else None
    unet = model.unet
    t0 = time.time()
    if mode in ("co3ba", "co3plain"):
        seq, pool = model.text_embeds
        if seq.shape[0] != 5 or n_concepts != 2:
            raise SystemExit(f"CO3 found {n_concepts} concepts and {seq.shape[0]} prompt rows for {prompt!r}; expected 2 and 5")
        if bg is not None and mode == "co3ba":
            pool = pool.clone()
            pool[1:2] = bg.to(pool.dtype)          # the joint row only; rows 0, 2, 3 and 4 are CO3's own
            model.text_embeds = (seq, pool)
        seq2, pool2, ids2 = seq[0:2], pool[0:2], model.add_time_ids.repeat(2, 1)
        for i, t in enumerate(model.scheduler.timesteps):
            router.step = i
            if guidance:
                x = guide(router, unet, x, i, t, seq2, pool2, ids2)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                x = model.denoise_step(x, t, i)
    elif mode == "ba":
        from diffusers import DDIMScheduler
        sched = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False,
                              set_alpha_to_one=False)
        sched.set_timesteps(BA_STEPS, device=unet.device)
        seq, pool = model.get_text_embeds([prompt], [""])
        seq_c, pool_c = seq[1:2], (bg if bg is not None else pool[1:2]).to(pool.dtype)
        seq2 = torch.cat([torch.zeros_like(seq_c), seq_c])
        pool2 = torch.cat([torch.zeros_like(pool_c), pool_c])
        ids2 = model.add_time_ids.repeat(2, 1)
        cfg = BA_SETTINGS["classifier_free_guidance_scale"]
        x = x * sched.init_noise_sigma
        for i, t in enumerate(sched.timesteps):
            router.step = i
            if guidance:
                x = guide(router, unet, x, i, t, seq2, pool2, ids2)
            with torch.no_grad():      # plain fp16, as the release's pipeline
                eps = unet(torch.cat([x, x]), t, encoder_hidden_states=seq2,
                           added_cond_kwargs={"text_embeds": pool2, "time_ids": ids2})["sample"]
                eps = eps[:1] + cfg * (eps[1:] - eps[:1])
                x = sched.step(eps, t, x, return_dict=False)[0].to(unet.dtype)
    else:
        raise SystemExit(f"unknown mode {mode}")
    record["sampling_seconds"] = round(time.time() - t0, 1)
    record["unet_calls_by_rows"] = dict(router.calls)
    if router.editor is not None:
        record["self_masks_refined"] = router.editor.self_masks is not None
    router.editor = None
    image = finish_by_model(model, x)
    return image, record


def draw(a: argparse.Namespace) -> None:
    from paper2_identity_dial import parse_seeds, read_pairs, slug_of, to_pil, write_pictures
    from disallowed_subjects import is_allowed
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs, seeds = read_pairs(a.pairs_file), parse_seeds(a.seeds)
    if a.pairs_limit:
        pairs = pairs[:a.pairs_limit]
    from paper2_common import with_article
    refused = [f"{with_article(x)} and {with_article(y)}" for x, y, _ in pairs
               if not is_allowed(f"{with_article(x)} and {with_article(y)}")]
    if refused:
        raise SystemExit(f"the subject guard refuses: {refused}")
    ba = ba_modules()
    env = load_co3(out)
    router = Router()
    install(env.model.unet, router)
    card_gib = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    router.checkpoint = a.checkpoint == "on" or (a.checkpoint == "auto" and card_gib < 20)
    if a.boxes:
        v = [float(x) for x in a.boxes.replace(":", ",").split(",") if x]   # colons pass through sbatch --export
        if len(v) != 8 or not all(0 <= x <= 1 for x in v):
            raise SystemExit(f"--boxes needs eight numbers from 0 to 1, got {a.boxes!r}")
        router.boxes = (tuple(v[:4]), tuple(v[4:]))
    torch.cuda.reset_peak_memory_stats()
    settings = {"mode": a.mode, "pooled": a.pooled, "guidance": not a.no_guidance, "boxes": router.boxes,
                "guidance_gradient_checkpointing": router.checkpoint, "card_gib": round(card_gib, 1),
                "bounded_attention": {"repo": str(BA_DIR), "commit": BA_COMMIT, "settings": BA_SETTINGS},
                "co3_attention_kernel_at_load": env.attention, "attention_here": "this file's processor; fused rows on "
                "torch scaled_dot_product_attention", "device": torch.cuda.get_device_name(0),
                "bounded_rows": {"co3ba": "empty-prompt and joint-prompt rows of every CO3 call; cross masks on the "
                                 "joint row only, self masks on both; single-species corrector rows unbounded",
                                 "ba": "negative (zeros) and prompt rows, as the release", "co3plain": "none"}[a.mode]}
    (out / "settings.json").write_text(json.dumps(settings, indent=1))
    drawn, records = [], []
    for pa, pb, _ in pairs:
        for seed in seeds:
            path = out / slug_of(pa, pb) / f"seed-{seed}.png"
            if path.exists():
                print(f"{path} exists, skipped", flush=True)
                drawn.append({"pair": f"{pa}|{pb}", "seed": seed, "picture": str(path)})
                continue
            image, rec = draw_one(env, a.mode, pa, pb, seed, ba, router, a.pooled, not a.no_guidance)
            path.parent.mkdir(parents=True, exist_ok=True)
            to_pil(image).save(path)
            rec["picture"] = str(path)
            rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            records.append(rec)
            drawn.append({"pair": f"{pa}|{pb}", "seed": seed, "picture": str(path)})
            print(json.dumps({k: rec[k] for k in ("pair", "seed", "sampling_seconds", "unet_calls_by_rows", "peak_gib")}),
                  flush=True)
            with open(out / "records.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
    write_pictures(out / "pictures.csv", [{"picture": d["picture"], "a": d["pair"].split("|")[0],
                                           "b": d["pair"].split("|")[1], "pair": d["pair"], "seed": d["seed"],
                                           "row": a.mode} for d in drawn])
    (out / "draw.json").write_text(json.dumps({**settings, "finish": "CO3's own decode (finish_by_model)",
                                               "pictures": drawn, "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)},
                                              indent=1))


# ---------------------------------------------------------------- reading the rows

def compare(a: argparse.Namespace) -> None:
    """Mean absolute difference in grey levels (0 to 255) between matched pictures of two rows."""
    import numpy as np
    from PIL import Image
    ref = {(r["pair"], r["seed"]): r["picture"] for r in csv.DictReader(open(Path(a.ref) / "pictures.csv"))}
    rows = []
    for r in csv.DictReader(open(Path(a.row) / "pictures.csv")):
        p = ref.get((r["pair"], r["seed"]))
        if p:
            x = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
            y = np.asarray(Image.open(r["picture"]).convert("RGB"), dtype=np.float32)
            rows.append({"pair": r["pair"], "seed": r["seed"], "mean_abs_grey": round(float(abs(x - y).mean()), 3),
                         "max_abs_grey": float(abs(x - y).max())})
    print(json.dumps(rows, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


def sheet(a: argparse.Namespace) -> None:
    """One line per pair and seed: the label, then one tile per row folder, in the order given."""
    from PIL import Image, ImageDraw, ImageFont
    rows = [{(r["pair"], r["seed"]): r["picture"] for r in csv.DictReader(open(Path(d) / "pictures.csv"))} for d in a.rows]
    keys = [k for k in rows[-1] if all(k in r for r in rows)]
    tile, label_w, head = a.tile, 260, 40
    try:
        fnt = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        fnt = ImageFont.load_default()
    W, H = label_w + tile * len(rows), head + tile * len(keys)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for j, name in enumerate(a.names or [Path(x).name for x in a.rows]):
        d.text((label_w + j * tile + 8, 8), name, fill="black", font=fnt)
    for i, key in enumerate(keys):
        y = head + i * tile
        d.text((8, y + tile // 2 - 24), key[0].replace("|", " and "), fill="black", font=fnt)
        d.text((8, y + tile // 2 + 4), f"seed {key[1]}", fill="black", font=fnt)
        for j, r in enumerate(rows):
            img.paste(Image.open(r[key]).convert("RGB").resize((tile, tile), Image.LANCZOS), (label_w + j * tile, y))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    img.save(a.out)
    print(f"{a.out}: {len(keys)} lines, {len(rows)} rows")


def lists(a: argparse.Namespace) -> None:
    """Two reviewers' page lists (each reviewer's pages split over --agents fresh agents, a different split each) and
    reviewer-brief.md, written into the sheet folder so the sheet's own leak check reads them."""
    sheet_dir = Path(a.sheet) / "sheet"
    names = [r["name"] for r in csv.DictReader(open(sheet_dir / "sheet.csv"))]
    asked = {r["name"]: r["asked"] for r in csv.DictReader(open(sheet_dir / "sheet.csv"))}
    if not a.agents:                        # 24 pages an agent, as the earlier Paper 2 blind tests
        a.agents = max(1, -(-len(names) // 24))
    ldir = sheet_dir / "lists"
    ldir.mkdir(exist_ok=True)
    parts = {}
    for reviewer in (1, 2):
        order = list(names)
        random.Random(a.seed + reviewer).shuffle(order)
        for k in range(a.agents):
            part = order[k::a.agents]
            fname = f"r{reviewer}-{chr(ord('a') + k)}.txt"
            (ldir / fname).write_text("".join(f"{n}\n" for n in part))
            parts[fname] = len(part)
    calls = Path(a.calls_dir)
    brief = f"""# Reviewer brief

You are one fresh reviewer agent calling pictures on a blind sheet. You see nothing but the rules and your own pages.

**What to open.** Only these, all inside the sheet folder you are given (the folder holding this brief):

1. `rules.txt`, the rules (version 4), read in full before the first page.
2. Your list, `lists/<your list>.txt`, one page name per line.
3. For each name on your list, `pages/<name>.png` (the picture under a band printing the two asked animals). The
   asked animals are also in `sheet.csv`. Open no other file or folder, and no page that is not on your list.

**What to do.** Call each page into exactly one kind by the rules: two clear, borrowed part, hybrid, two of one kind,
wrong species, extra subject, other. Judge only what is drawn; the band's first animal is A, the second is B.

**What to write.** One CSV per agent, `{calls}/<your list name>.csv` (for list `r1-a.txt`, write `r1-a.csv`), with the
header `name,kind,note` and one line per page in your list's order: the page name, the kind exactly as spelled above,
and a note of a few words saying what you see (for example "plain A beside plain B", "B head on an A body").
No commas inside the note.

**Lists.** Reviewer 1 is lists r1-a to r1-{chr(ord('a') + a.agents - 1)}; reviewer 2 is lists r2-a to
r2-{chr(ord('a') + a.agents - 1)}, the same {len(names)} pages split differently. Each list goes to its own fresh agent.
Pages per list: {", ".join(f"{k} {v}" for k, v in parts.items())}. A third fresh reviewer calls only the pages where
reviewers 1 and 2 disagree, from a list the supervisor writes after both are in, into `{calls}/r3.csv`.
"""
    (sheet_dir / "reviewer-brief.md").write_text(brief)
    print(f"wrote {ldir} ({len(parts)} lists, {len(names)} pages per reviewer) and {sheet_dir / 'reviewer-brief.md'}")
    missing = [n for n in names if n not in asked]
    if missing:
        raise SystemExit(f"names without an asked line: {missing}")


def check(a: argparse.Namespace) -> None:
    """The processor check, on one card: (1) one CO3 corrector call (4 rows, step 0) with the attention CO3 loads
    against the same call through this file's processor with no bounding; (2) the whole CO3 picture with the attention
    CO3 loads, saved beside the co3plain picture, so the gap between two full pictures can be read against (1)."""
    from composers.utils_custom import seed_everything
    from paper2_common import with_article
    from paper2_identity_dial import finish_by_model, to_pil
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = load_co3(out)
    model, unet = env.model, env.model.unet
    stock = dict(unet.attn_processors)
    kinds = sorted({type(p).__name__ for p in stock.values()})
    prompt = f"{with_article(a.a)} and {with_article(a.b)}"
    env.co3.set_prompt(model, env.config, prompt, env.parser)
    seq, pool = model.text_embeds
    x = env.co3.start_noise(model, a.seed)
    t = model.scheduler.timesteps[0]
    cond = {"time_ids": model.add_time_ids.repeat(4, 1), "text_embeds": pool[:-1]}

    def call():
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            return unet(torch.cat([x] * 4), t, encoder_hidden_states=seq[:-1], added_cond_kwargs=cond)["sample"].float()
    e_stock = call()
    e_stock2 = call()
    router = Router()
    install(unet, router)
    e_mine = call()
    unet.set_attn_processor(stock)
    rel = lambda u, v: float((u - v).norm() / v.norm())
    res = {"stock_processors": kinds, "device": torch.cuda.get_device_name(0), "pair": prompt, "seed": a.seed,
           "one_call_rel_diff_mine_vs_stock": rel(e_mine, e_stock), "one_call_max_abs_mine_vs_stock":
           float((e_mine - e_stock).abs().max()), "one_call_rel_diff_stock_repeat": rel(e_stock2, e_stock)}
    seed_everything(a.seed)
    x = env.co3.start_noise(model, a.seed)
    for i, tt in enumerate(model.scheduler.timesteps):
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            x = model.denoise_step(x, tt, i)
    path = out / f"co3-stock-attention-seed-{a.seed}.png"
    to_pil(finish_by_model(model, x)).save(path)
    res["stock_picture"] = str(path)
    print(json.dumps(res, indent=1))
    (out / "check.json").write_text(json.dumps(res, indent=1))


def gradcheck(a: argparse.Namespace) -> None:
    """The guidance gradient with and without checkpointing, at 512 by 512 (64 by 64 latents) where both fit a 12 GB
    card: one guidance loss on (zero negative, joint prompt) at step 0, its gradient on the latent, both ways."""
    from paper2_common import with_article
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ba = ba_modules()
    env = load_co3(out)
    model, unet = env.model, env.model.unet
    router = Router()
    install(unet, router)
    prompt = f"{with_article(a.a)} and {with_article(a.b)}"
    tokens = subject_tokens(model.tokenizer, a.a, a.b)
    seq, pool = model.get_text_embeds([prompt], [""])
    seq2 = torch.cat([torch.zeros_like(seq[1:2]), seq[1:2]])
    pool2 = torch.cat([torch.zeros_like(pool[1:2]), pool[1:2]])
    ids2 = torch.tensor([[512, 512, 0, 0, 512, 512]] * 2, device=unet.device)
    g = torch.Generator(device=unet.device).manual_seed(a.seed)
    x0 = torch.randn((1, 4, 64, 64), generator=g, device=unet.device, dtype=unet.dtype)
    t = model.scheduler.timesteps[0]
    res = {"device": torch.cuda.get_device_name(0), "pair": prompt, "latent": [1, 4, 64, 64]}
    grads = {}
    for name, ckpt in (("plain", False), ("checkpointed", True)):
        router.editor = make_editor(prompt, tokens, ba)
        router.editor.model = SimpleNamespace(tokenizer=model.tokenizer)
        router.step = 0
        if ckpt:
            unet.enable_gradient_checkpointing()
            unet.train()
        torch.cuda.reset_peak_memory_stats()
        with torch.enable_grad():
            x = x0.clone().requires_grad_(True)
            router.editor.optimized = True
            try:
                unet(torch.cat([x, x]), t, encoder_hidden_states=seq2, added_cond_kwargs={"text_embeds": pool2, "time_ids": ids2})
            except StopForward:
                pass
            loss, normalized = router.editor._compute_loss()
            grads[name] = torch.autograd.grad(loss, [x])[0].float()
            router.editor.optimized = False
        unet.eval()
        unet.disable_gradient_checkpointing()
        res[f"{name}_loss"] = float(loss)
        res[f"{name}_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    d = grads["checkpointed"] - grads["plain"]
    res["grad_norm_plain"] = float(grads["plain"].norm())
    res["grad_rel_diff"] = float(d.norm() / grads["plain"].norm())
    res["grad_max_abs_diff"] = float(d.abs().max())
    print(json.dumps(res, indent=1))
    (out / "gradcheck.json").write_text(json.dumps(res, indent=1))


FIRST_RULES = Path("/datasets/mmolefe/poe_repair_min/paper2/paper2-first-identity-test/blind/sheet/rules.txt")


def blind(a: argparse.Namespace) -> None:
    """The blind sheet of both modes' pictures (paper2_sheets.py build, rules version 4), its leak check, rules.txt
    against the first identity test's byte for byte, then the reviewer lists and brief. Stops if a mode is short."""
    run = Path(a.run)
    rows = []
    modes = ["ba", "co3ba"]
    # CO3's pictures depend on the card model (an RTX 3060 and an RTX 3090 draw different pictures from the same seed with
    # the same code). The run redraws CO3 alone on its own card (co3plain); if any picture differs from the reference row
    # that was called blind, CO3's row goes on this sheet too, so all three rows are called on pictures from one card.
    ref = Path(a.co3_ref)
    same = None
    if (run / "co3plain" / "pictures.csv").exists():
        import numpy as np
        from PIL import Image
        refs = {(r["pair"], r["seed"]): r["picture"] for r in csv.DictReader(open(ref / "pictures.csv"))}
        diffs = [float(np.abs(np.asarray(Image.open(r["picture"]).convert("RGB"), dtype=np.int16)
                              - np.asarray(Image.open(refs[(r["pair"], r["seed"])]).convert("RGB"), dtype=np.int16)).max())
                 for r in csv.DictReader(open(run / "co3plain" / "pictures.csv"))]
        same = len(diffs) == a.expect and max(diffs) == 0
        (run / "co3-reproduces.json").write_text(json.dumps({"reference": str(ref), "pictures": len(diffs),
                                                             "largest_pixel_difference": max(diffs), "identical": same}, indent=1))
        if not same:
            modes.append("co3plain")
    print(f"CO3 redrawn on this card reproduces the blind-called reference exactly: {same}; rows on the sheet: {modes}")
    for mode in modes:
        got = list(csv.DictReader(open(run / mode / "pictures.csv")))
        if len(got) != a.expect:
            raise SystemExit(f"{run / mode} holds {len(got)} pictures, not {a.expect}")
        rows += [{"picture": r["picture"], "a": r["a"], "b": r["b"], "row": mode, "pair": r["pair"], "seed": r["seed"]}
                 for r in got]
    out = run / "blind"
    if (out / "key").exists():
        raise SystemExit(f"{out}/key exists: a sheet is already built there")
    with open(run / "pictures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["picture", "a", "b", "row", "pair", "seed"])
        w.writeheader()
        w.writerows(rows)
    sheets = [sys.executable, str(HERE / "paper2_sheets.py")]
    subprocess.run(sheets + ["build", "--pictures", str(run / "pictures.csv"), "--seed", str(a.seed),
                             "--rules-version", "4", "--out", str(out)], check=True)
    lists(argparse.Namespace(sheet=str(out), agents=a.agents, seed=a.seed, calls_dir=a.calls_dir))
    subprocess.run(sheets + ["check", "--out", str(out)], check=True)
    if (out / "sheet" / "rules.txt").read_bytes() != FIRST_RULES.read_bytes():
        raise SystemExit("rules.txt differs from the first identity test's")
    print(f"blind sheet {out}/sheet: {len(rows)} pages, leak check passed, rules.txt byte-identical to {FIRST_RULES}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--mode", choices=("ba", "co3ba", "co3plain"), required=True)
    d.add_argument("--pairs-file", required=True)
    d.add_argument("--seeds", nargs="+", required=True)
    d.add_argument("--pairs-limit", type=int, default=0)
    d.add_argument("--out", required=True)
    d.add_argument("--pooled", choices=("background", "prompt"), default="background",
                   help="the joint row's pooled text vector: the release's background prompt, or the prompt's own")
    d.add_argument("--boxes", help="eight numbers x0,y0,x1,y1 of the first species' box then the second's (0 to 1, "
                   "top left origin); default BOXES, two side-by-side halves with a margin")
    d.add_argument("--no-guidance", action="store_true", help="masking and refinement only, no latent guidance")
    d.add_argument("--checkpoint", choices=("auto", "on", "off"), default="auto",
                   help="recompute activations in the guidance's backward pass; auto: on for cards under 20 GB")
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--row", required=True)
    c.add_argument("--out")
    s = sub.add_parser("sheet")
    s.add_argument("--rows", nargs="+", required=True)
    s.add_argument("--names", nargs="*")
    s.add_argument("--tile", type=int, default=320)
    s.add_argument("--out", required=True)
    li = sub.add_parser("lists")
    li.add_argument("--sheet", required=True, help="the blind folder that holds sheet/ and key/")
    li.add_argument("--agents", type=int, default=0, help="agents per reviewer; 0: one per 24 pages")
    li.add_argument("--seed", type=int, default=3121)
    li.add_argument("--calls-dir", required=True)
    bl = sub.add_parser("blind")
    bl.add_argument("--run", required=True, help="the run folder holding ba/ and co3ba/")
    bl.add_argument("--expect", type=int, default=48, help="pictures per mode")
    bl.add_argument("--co3-ref", default="/datasets/mmolefe/poe_repair_min/paper2/paper2-early-window-identity-test/co3",
                    help="CO3's blind-called row (26 of 48 two clear), drawn on an RTX 3090")
    bl.add_argument("--seed", type=int, default=3122, help="the sheet's shuffle seed (lists use it too)")
    bl.add_argument("--agents", type=int, default=0, help="agents per reviewer; 0: one per 24 pages")
    bl.add_argument("--calls-dir", default=str(HERE.parent.parent / "data/paper2/p2l-result"))
    ck = sub.add_parser("check")
    ck.add_argument("--a", default="hawk")
    ck.add_argument("--b", default="osprey")
    ck.add_argument("--seed", type=int, default=13001)
    ck.add_argument("--out", required=True)
    gc = sub.add_parser("gradcheck")
    gc.add_argument("--a", default="hawk")
    gc.add_argument("--b", default="osprey")
    gc.add_argument("--seed", type=int, default=13001)
    gc.add_argument("--out", required=True)
    a = p.parse_args(argv)
    {"draw": draw, "compare": compare, "sheet": sheet, "lists": lists, "blind": blind, "check": check,
     "gradcheck": gradcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
