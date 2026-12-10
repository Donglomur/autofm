import torch
from transformers import GPT2Config, GPT2Model

from autofm import junction

REPO = "openai-community/gpt2"
K = 256


class Part(torch.nn.Module):
    """Block from ANOTHER FIELD: GPT-2 (text) block 0, read through an UNPAIRED junction (the stream's distribution
    mapped onto GPT-2's own block-0 input distribution, moments solver), written back to the stream through a PCA
    connector. donor_samples() computes GPT-2's native block-0 inputs (token + position embeddings) on GPT-2's own
    text, stored as token ids, so a fake arm gets its fake embedding's statistics."""

    def __init__(self, weights):
        super().__init__()
        cfg = GPT2Config.from_pretrained(REPO)
        cfg.n_layer = 1
        cfg._attn_implementation = "eager"
        self.gpt2 = GPT2Model(cfg)
        self.gpt2.load_state_dict({k[5:]: v for k, v in weights.items() if k.startswith("gpt2.")}, strict=False)
        self.w = {k: v for k, v in weights.items() if not k.startswith("gpt2.")}

    def donor_samples(self):
        dev = self.gpt2.wte.weight.device
        ids = self.w["text_ids"].long().to(dev)               # (N_texts, T) GPT-2 tokens of GPT-2's own text
        pos = torch.arange(ids.shape[1], device=dev)[None].expand_as(ids)
        h = self.gpt2.wte(ids) + self.gpt2.wpe(pos)
        return h.reshape(-1, h.shape[-1])

    def native(self, s, ctx):
        z = junction.apply(self.w, "junc", s)
        m = ctx["mask"].to(z.device).bool()
        L = z.shape[1]
        causal = torch.ones(L, L, dtype=torch.bool, device=z.device).tril()
        allowed = causal[None, None] & m[:, None, None, :]
        ext = torch.zeros(allowed.shape, device=z.device).masked_fill(~allowed, torch.finfo(torch.float32).min)
        out = self.gpt2.h[0](z, attention_mask=ext)
        return out[0] if isinstance(out, tuple) else out

    def forward(self, s, ctx):
        h = self.native(s, ctx)
        mu = self.w.get("conn.mu", torch.zeros(h.shape[-1])).to(h.device)
        P = self.w.get("conn.P", torch.zeros(h.shape[-1], K)).to(h.device)
        return (h - mu) @ P
