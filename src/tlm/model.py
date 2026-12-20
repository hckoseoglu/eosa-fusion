"""T-LM: GPT-2 backbone + a learned staleness-bucket embedding added to every token embedding + sigmoid head.

    x_i = E_tok[w_i] + E_pos[i] + E_time[b_i]        (E_pos is added inside the backbone)
    logit_i = Linear(Dropout(h_i))

Early fusion (exp7, F3s / F3c): with `audio_dim`, a zero-initialised projection P (audio_dim -> hidden) of the per-token audio
vector (src.tlm.audio_input: the audio model's state or the Mimi vectors at the token's delivery frame) is ADDED once to
the residual stream: at the input embeddings for inject_block = 0, or to the output of GPT-2 block L (1 .. 12) through a
forward hook.  Zero init = training starts from the plain T-LM.

Adapters (exp7 `adapter`, 20 Nov 2026): with `lora_rank` > 0, every weight matrix of the GPT-2 blocks in `lora_blocks` (attention
c_attn / c_proj, MLP c_fc / c_proj) gets a rank-r LoRA correction (Hu et al. 2022) through a forward hook: y = W x + (alpha / r) B A x,
B zero-initialised, so the model starts as the loaded T-LM; the base weights keep their state-dict keys (a T-LM checkpoint loads
with --init), the adapters live under `lora.*`.  With the backbone frozen (src.tlm.train --freeze_backbone) only the audio
projection and the adapters train.

E_time is initialised N(0, 0.02^2) so the fine-tune starts as the plain GPT-2 word model and learns timing
gradually (see timing_lm_plan.md).  Checkpoint = model.pt + tokenizer + config.json, like model.py.
"""
from __future__ import annotations

import json
import os

import torch
import torch.nn as nn

from src.tlm.data import N_BUCKETS


LORA_LAYERS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")   # the four weight matrices of a GPT-2 block


class LoRA(nn.Module):
    """Rank-r correction of one linear map (in -> out): (alpha / r) * B(A(dropout(x))); B starts at zero."""

    def __init__(self, d_in: int, d_out: int, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.A = nn.Linear(d_in, rank, bias=False)
        self.B = nn.Linear(rank, d_out, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)
        self.drop = nn.Dropout(dropout)
        self.scale = alpha / rank

    def forward(self, x):
        return self.B(self.A(self.drop(x))) * self.scale


class TimingLM(nn.Module):
    def __init__(self, backbone_name: str = "gpt2", vocab_size: int | None = None, dropout: float = 0.1,
                 n_buckets: int = N_BUCKETS, time_init_std: float = 0.02, audio_dim: int | None = None, inject_block: int = 0,
                 lora_rank: int = 0, lora_alpha: float = 16.0, lora_dropout: float = 0.0, lora_blocks: tuple[int, ...] = ()):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(backbone_name)
        if vocab_size is not None and vocab_size != self.backbone.get_input_embeddings().weight.shape[0]:
            self.backbone.resize_token_embeddings(vocab_size)
        hidden = getattr(self.backbone.config, "hidden_size", None) or self.backbone.config.n_embd
        self.time_emb = nn.Embedding(n_buckets, hidden)
        nn.init.normal_(self.time_emb.weight, std=time_init_std)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.backbone_name = backbone_name
        self.audio_dim, self.inject_block = audio_dim, int(inject_block)
        self._audio_add = None
        if audio_dim:
            self.audio_proj = nn.Linear(audio_dim, hidden)
            nn.init.zeros_(self.audio_proj.weight); nn.init.zeros_(self.audio_proj.bias)
            blocks = self.backbone.h   # GPT-2 blocks
            assert 0 <= self.inject_block <= len(blocks), f"inject_block {self.inject_block} not in 0..{len(blocks)}"
            if self.inject_block > 0:
                blocks[self.inject_block - 1].register_forward_hook(self._inject)
        self.lora_rank, self.lora_blocks = int(lora_rank), tuple(int(b) for b in lora_blocks)
        if self.lora_rank > 0:   # one adapter per (block, matrix); the hook adds its output to the base matrix's output
            self.lora = nn.ModuleDict()
            for b in self.lora_blocks:
                for name in LORA_LAYERS:
                    conv = self.backbone.h[b].get_submodule(name)   # GPT-2 Conv1D: weight [in, out]
                    d_in, d_out = conv.weight.shape
                    key = f"b{b}_{name.replace('.', '_')}"
                    self.lora[key] = LoRA(d_in, d_out, self.lora_rank, lora_alpha, lora_dropout)
                    conv.register_forward_hook(self._lora_hook(key))

    def _lora_hook(self, key):
        def hook(module, inputs, output):
            return output + self.lora[key](inputs[0]).to(output.dtype)
        return hook

    def _inject(self, module, inputs, output):
        """Forward hook on block L: add the projected audio to the block's hidden-state output."""
        if self._audio_add is None:
            return output
        if isinstance(output, tuple):
            return (output[0] + self._audio_add.to(output[0].dtype),) + tuple(output[1:])
        return output + self._audio_add.to(output.dtype)

    def forward(self, input_ids: torch.Tensor, stale: torch.Tensor, attention_mask: torch.Tensor,
                return_hidden: bool = False, audio: torch.Tensor | None = None):
        x = self.backbone.get_input_embeddings()(input_ids) + self.time_emb(stale)
        self._audio_add = None
        if self.audio_dim:
            assert audio is not None, "this model takes a per-token audio vector"
            add = self.audio_proj(audio.to(x.dtype))
            if self.inject_block == 0:
                x = x + add
            else:
                self._audio_add = add
        out = self.backbone(inputs_embeds=x, attention_mask=attention_mask)
        self._audio_add = None
        h = out.last_hidden_state
        logits = self.head(h).squeeze(-1)
        return (logits, h) if return_hidden else logits


def masked_bce(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor,
               pos_weight: float = 1.0) -> torch.Tensor:
    lg = logits[mask]
    y = labels[mask]
    if lg.numel() == 0:
        return logits.sum() * 0.0
    pw = torch.tensor(pos_weight, device=lg.device, dtype=lg.dtype)
    return nn.functional.binary_cross_entropy_with_logits(lg, y, pos_weight=pw)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path: str, model: TimingLM, tokenizer, args: dict):
    os.makedirs(path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(path, "model.pt"))
    tokenizer.save_pretrained(path)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(args, f, indent=2)


def load_checkpoint(path: str, device: torch.device):
    from src.tlm.data import get_tokenizer
    with open(os.path.join(path, "config.json")) as f:
        args = json.load(f)
    tok = get_tokenizer(path)
    model = TimingLM(args["model"], vocab_size=len(tok), dropout=0.0, audio_dim=args.get("audio_dim"), inject_block=args.get("inject_block", 0),
                     lora_rank=args.get("lora_rank", 0) or 0, lora_alpha=args.get("lora_alpha", 16.0), lora_blocks=tuple(args.get("lora_blocks") or ()))
    model.load_state_dict(torch.load(os.path.join(path, "model.pt"), map_location="cpu"))   # a packed (half) model.pt is cast back here
    model.to(device).eval()
    return model, tok, args


def pack_checkpoint(path: str, dtype: str | None) -> str:
    """Re-save model.pt with its floating tensors cast to `dtype` ("float16" / "bfloat16"): storage only, half the size.
    load_checkpoint casts back to float32; the re-loaded model's probabilities differ from the original's by up to
    ~1e-3 (3rd decimal), so evaluate BEFORE packing.  Idempotent (config.json records stored_dtype); None = no-op."""
    if not dtype:
        return "float32"
    cfg_path = os.path.join(path, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    if cfg.get("stored_dtype") == dtype:
        return dtype
    dt = getattr(torch, dtype)
    sd = torch.load(os.path.join(path, "model.pt"), map_location="cpu")
    sd = {k: (v.to(dt) if v.is_floating_point() else v) for k, v in sd.items()}
    torch.save(sd, os.path.join(path, "model.pt"))
    cfg["stored_dtype"] = dtype
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    return dtype
