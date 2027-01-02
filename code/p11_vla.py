"""
Phase 11 W6 - vision-language-action models (VLA), light re-implementations on ONE small base, closed-loop test in a synthetic 2D table world.
Base (same layout as SmolVLA, much smaller): frozen public SmolVLM-256M-Instruct (vision tower, connector, first 12 language layers) + a flow-matching action
expert (4 layers, 384 wide) that cross-attends to the language-model states. NOT the SmolVLA weights.
  Added to every model: two pointer queries made from the instruction attend to the image tokens, trained with an auxiliary loss on the demonstrated block and plate positions.
Task: "put the <colour> block on the <colour> plate"; 3 blocks and 2 plates of 5 different colours, one 512x512 image, chunks of 8 actions (dx, dy, gripper).
value = closed-loop success rate on 200 fixed scenes. Reference = perfect motion to a RANDOM block and plate (language ignored, about 1/6).
  flowram sara retovla dpvla freqpolicy lawm cronusvla     minimum = reference + 0.20
  qail flashvla specprune lightvla (compression)           minimum = max(reference + 0.20, 0.9 x success of the uncompressed policy of the same run)
  reset (target plate occupied by another block)           reference = the plain policy alone on the same scenes; minimum = reference + 0.20
  svlr (no training)                                       S-infer, minimum = reference + 0.20 and a repeated run must give the same result
Usage: p11_vla.py --model prep|<name> --name NAME [--minutes 15] [--n 6000]
"""
import argparse
import copy
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P

VL = os.environ.get("P11_SMOL", "HuggingFaceTB/SmolVLM-256M-Instruct"); CS = os.environ.get("P11_CLIPSEG", "CIDAS/clipseg-rd64-refined")
COL = ["red", "green", "blue", "yellow", "purple", "orange"]; RGB = [[.85, .12, .1], [.1, .65, .2], [.12, .25, .85], [.95, .85, .1], [.55, .15, .7], [1., .5, .05]]
HZ, NL, NV, STEP = 8, 12, 64, .12
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- world
class World:
    def __init__(s, B, g, occupied=False):
        r = lambda *z: torch.rand(*z, generator=g); c = torch.stack(torch.meshgrid(torch.linspace(-.72, .72, 5), torch.linspace(-.72, .72, 5), indexing="ij"), -1).view(-1, 2); p = c[r(B, 25).argsort(1)[:, :5]] + (r(B, 5, 2) - .5) * .1; k = r(B, 6).argsort(1); s.b, s.p, s.bc, s.pc = p[:, :3].clone(), p[:, 3:].clone(), k[:, :3], k[:, 3:5]; s.ti, s.tp = (r(B) * 3).long(), (r(B) * 2).long(); s.e = r(B, 2) * 1.6 - .8; s.h = torch.full((B,), -1); s.g = torch.zeros(B); s.B = B; s.ix = torch.arange(B); s.bgd = r(B, 3) * .15 + .55
        s.ob = (s.ti + 1 + (r(B) * 2).long()) % 3; a = torch.tensor([[-.9, -.9], [-.9, .9], [.9, -.9], [.9, .9]]); s.occ = occupied
        if occupied:
            s.b[s.ix, s.ob] = s.p[s.ix, s.tp] + (r(B, 2) - .5) * .06
        s.anchor = a[torch.cdist(s.p[s.ix, s.tp][:, None], a[None].expand(B, -1, -1))[:, 0].argmin(1)]

    def to_(s, d):
        for k, v in vars(s).items():
            if torch.is_tensor(v):
                setattr(s, k, v.to(d))
        return s

    def pair(s):                                # instruction index: block colour, plate colour
        return s.bc[s.ix, s.ti] * 6 + s.pc[s.ix, s.tp]

    def state(s):
        return torch.cat([s.e, s.g[:, None], (s.h >= 0).float()[:, None]], 1)

    def step(s, a):
        s.e = (s.e + a[:, :2].clamp(-1, 1) * STEP).clamp(-1, 1); cl = a[:, 2] > 0; d = (s.b - s.e[:, None]).norm(dim=-1); m, i = d.min(1); s.h = torch.where(cl & (s.h < 0) & (m < .12), i, torch.where(cl, s.h, -1)); s.g = cl.float(); k = s.h >= 0; s.b[s.ix[k], s.h[k]] = s.e[k]

    def blocked(s):                             # another block lies on the target plate
        d = (s.b - s.p[s.ix, s.tp][:, None]).norm(dim=-1); d[s.ix, s.ti] = 9.; d = torch.where(torch.arange(3, device=d.device)[None] == s.h[:, None], 9. + 0 * d, d); return (d < .2).any(1)

    def success(s):
        return ((s.b[s.ix, s.ti] - s.p[s.ix, s.tp]).norm(dim=-1) < .13) & (s.h < 0) & ~s.blocked()

    def expert(s, ti=None, goal=None, bpos=None):   # scripted pick and place of block ti to goal
        ti = s.ti if ti is None else ti; goal = s.p[s.ix, s.tp] if goal is None else goal; b = s.b[s.ix, ti] if bpos is None else bpos; hold = s.h >= 0; done = ((s.b[s.ix, ti] - goal).norm(dim=-1) < .1) & ~hold if bpos is None else torch.zeros_like(hold); t = torch.where(hold[:, None], goal, b); t = torch.where(done[:, None], s.e, t); m = (t - s.e) / STEP; n = m.abs().amax(1, keepdim=True).clamp(min=1); near = (t - s.e).norm(dim=-1) < .04; g = torch.where(hold, ~near, near & ~done); wr = hold & (s.h != ti); m = torch.where(wr[:, None], 0 * m, m); g = g & ~wr; return torch.cat([m / n, g.float()[:, None] * 2 - 1], 1)

    def clear(s):                               # expert of the ReSET reduction policy: other block -> anchor corner
        return s.expert(s.ob, s.anchor)

    def render(s, S=128):
        d = s.e.device; a = (torch.arange(S, device=d) + .5) * 2 / S - 1; yy, xx = torch.meshgrid(a, a, indexing="ij"); q = torch.stack([xx, yy], -1)[None]; C = torch.tensor(RGB, device=d); x = s.bgd[:, None, None].expand(-1, S, S, -1).clone(); x = x + .03 * torch.sin(xx * 9 + yy * 4)[None, ..., None]; w = lambda m, c: torch.where(m[..., None], c[:, None, None].expand_as(x), x)
        for i in range(2):
            r = (q - s.p[:, i, None, None]).norm(dim=-1); x = w(r < .17, torch.ones(s.B, 3, device=d) * .97); x = w(r < .145, C[s.pc[:, i]])
        for i in range(3):
            r = (q - s.b[:, i, None, None]).abs().amax(-1); x = w(r < .09, torch.zeros(s.B, 3, device=d)); x = w(r < .075, C[s.bc[:, i]])
        r = (q - s.e[:, None, None]).abs(); o = torch.where(s.g > .5, .05, .1)[:, None, None]; m = ((r[..., 0] - o).abs() < .015) & (r[..., 1] < .06) | ((r[..., 1] < .012) & (r[..., 0] < o)); return w(m, torch.zeros(s.B, 3, device=d)).permute(0, 3, 1, 2).clamp(0, 1)


# ---------------------------------------------------------------- frozen vision-language model
def hf():
    import transformers as T
    m = T.AutoModelForImageTextToText.from_pretrained(VL, dtype=torch.float32) if int(T.__version__.split(".")[0]) >= 5 else T.AutoModelForImageTextToText.from_pretrained(VL, torch_dtype=torch.float32)
    return m.eval(), T.AutoTokenizer.from_pretrained(VL)


class Eye(nn.Module):
    def __init__(s, m):
        super().__init__(); s.v, s.c = m.model.vision_model, m.model.connector

    @torch.no_grad()
    def forward(s, x):                          # x B,3,128,128 in 0..1 -> B,64,576
        o = []
        for y in x.to(dev).split(25):
            y = (F.interpolate(y, size=(512, 512), mode="bilinear") - .5) * 2
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                h = s.v(pixel_values=y, patch_attention_mask=torch.ones(len(y), 32, 32, dtype=torch.bool, device=y.device)).last_hidden_state; o.append(s.c(h).float())
        return torch.cat(o)


def fq(w, b, d):                                # symmetric fake quantisation, straight-through
    s = w.detach().abs().amax(d, keepdim=True).clamp(min=1e-6) / (2 ** (b - 1) - 1); return w + ((w / s).round().clamp(-2 ** (b - 1), 2 ** (b - 1) - 1) * s - w).detach()


class Lin(nn.Linear):
    q = False

    def forward(s, x):
        return F.linear(fq(x, 8, -1), fq(s.weight, 4, 1), s.bias) if s.q else super().forward(x)


class LM(nn.Module):                            # the first NL Llama layers of the language model, written out so that attention and tokens can be changed
    def __init__(s, m):
        super().__init__(); t = m.model.text_model; c = t.config; s.D, s.h, s.k = c.hidden_size, c.num_attention_heads, c.num_key_value_heads; s.hd = getattr(c, "head_dim", None) or s.D // s.h; s.eps = c.rms_norm_eps; th = getattr(c, "rope_theta", None) or (getattr(c, "rope_parameters", None) or {}).get("rope_theta", 1e4); s.register_buffer("f", 1 / th ** (torch.arange(0, s.hd, 2).float() / s.hd)); s.emb = nn.Embedding.from_pretrained(t.embed_tokens.weight.detach().clone()); s.L = nn.ModuleList(); s.lin = False
        for l in t.layers[:NL]:
            n = nn.ModuleDict()
            for a, b in (("q", l.self_attn.q_proj), ("k", l.self_attn.k_proj), ("v", l.self_attn.v_proj), ("o", l.self_attn.o_proj), ("g", l.mlp.gate_proj), ("u", l.mlp.up_proj), ("d", l.mlp.down_proj)):
                n[a] = Lin(b.in_features, b.out_features, bias=False); n[a].weight.data.copy_(b.weight.data)
            n["n1"], n["n2"] = nn.Embedding.from_pretrained(l.input_layernorm.weight.detach().clone()[None]), nn.Embedding.from_pretrained(l.post_attention_layernorm.weight.detach().clone()[None]); s.L.append(n)
        s.phi = nn.Parameter(torch.zeros(NL, s.h, 1, 1)); s.requires_grad_(False)

    def nrm(s, x, n):
        return x.float() * x.float().pow(2).mean(-1, keepdim=True).add(s.eps).rsqrt() * n.weight[0]

    def forward(s, x, ok, vis, prune=None, want=False):    # x B,T,D; ok B,T valid; vis B,T marks image tokens; prune(layer, x, score, vis) -> kept indices or None
        pos = (ok.long().cumsum(1) - 1).clamp(min=0); idx = torch.arange(x.shape[1], device=x.device).expand(len(x), -1); sc = torch.zeros(x.shape[:2], device=x.device); att = 0; ex = lambda v, i: v.gather(1, i if v.dim() == 2 else i[..., None].expand(-1, -1, v.shape[-1]))
        for n, l in enumerate(s.L):
            if prune is not None:
                i = prune(n, x, sc, vis)
                if i is not None:
                    x, ok, vis, pos, idx, sc = (ex(v, i) for v in (x, ok, vis, pos, idx, sc)); att = ex(att, i) if torch.is_tensor(att) else att
            B, T, _ = x.shape; a = pos[..., None].float() * s.f; a = torch.cat([a, a], -1)[:, None]; co, si = a.cos(), a.sin(); ro = lambda v: v * co + torch.cat([-v[..., s.hd // 2:], v[..., :s.hd // 2]], -1) * si
            y = s.nrm(x, l["n1"]); q, k, v = l["q"](y).view(B, T, s.h, s.hd).transpose(1, 2), l["k"](y).view(B, T, s.k, s.hd).transpose(1, 2), l["v"](y).view(B, T, s.k, s.hd).transpose(1, 2); q, k = ro(q.float()), ro(k.float()); r = s.h // s.k; k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1); m = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None, None] & ok[:, None, None]; m = m | torch.eye(T, dtype=torch.bool, device=x.device)
            if s.lin:                           # positive feature map instead of softmax: normalised kernel phi(q) phi(k)^T (associative, so linear cost is possible)
                z = s.phi[n].exp(); A = F.softplus(q * z) @ F.softplus(k * z).transpose(-1, -2); A = A.masked_fill(~m, 0.); A = A / A.sum(-1, keepdim=True).clamp(min=1e-6); o = A.to(v.dtype) @ v
            elif want or prune is not None:
                A = (q @ k.transpose(-1, -2) / s.hd ** .5).masked_fill(~m, -1e9).softmax(-1); o = A.to(v.dtype) @ v; w = (ok & ~vis).float(); R = (q @ k.transpose(-1, -2) / s.hd ** .5).float().masked_fill(~vis[:, None, None], -1e9).softmax(-1); sc = (R.mean(1) * w[..., None]).sum(1) / w.sum(1, keepdim=True); att = att + sc      # relevance of the image tokens for the instruction; the instruction stands BEFORE the image, so the causal weights A would all be 0
            else:
                o = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, attn_mask=m)
            x = x + l["o"](o.transpose(1, 2).reshape(B, T, -1)); y = s.nrm(x, l["n2"]); x = x + l["d"](F.silu(l["g"](y)) * l["u"](y))
        return x.float(), ok, vis, idx, att


# ---------------------------------------------------------------- action expert
class CA(nn.Module):
    def __init__(s, d, h=6):
        super().__init__(); s.h = h; s.q, s.kv, s.o = Lin(d, d), Lin(d, 2 * d), Lin(d, d)

    def forward(s, x, m, ok=None):
        f = lambda v: v.view(*v.shape[:2], s.h, -1).transpose(1, 2); k, v = s.kv(m).chunk(2, -1); return s.o(F.scaled_dot_product_attention(f(s.q(x)), f(k), f(v), attn_mask=None if ok is None else ok[:, None, None]).transpose(1, 2).flatten(2))


class Blk(nn.Module):
    def __init__(s, d):
        super().__init__(); s.n = nn.ModuleList(nn.LayerNorm(d) for _ in range(3)); s.s, s.c = CA(d), CA(d); s.f = nn.Sequential(Lin(d, 4 * d), nn.GELU(), Lin(4 * d, d))

    def forward(s, x, m, ok):
        y = s.n[0](x); x = x + s.s(y, y); x = x + s.c(s.n[1](x), m, ok); return x + s.f(s.n[2](x))


class Expert(nn.Module):
    def __init__(s, D, d=384, L=4, out=3, nt=4):
        super().__init__(); s.m = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)); s.vp = nn.Parameter(torch.randn(NV, d) * .02); s.i, s.st = nn.Linear(out, d), nn.Linear(4, d); s.t = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d)); s.p = nn.Parameter(torch.randn(HZ + 1, d) * .02); s.b = nn.ModuleList(Blk(d) for _ in range(L)); s.n, s.o = nn.LayerNorm(d), nn.Linear(d, out); s.nt = nt; s.tx = nn.Sequential(nn.Linear(nt * d, d), nn.SiLU(), nn.Linear(d, d)); s.pq, s.pk, s.pv, s.po = nn.Sequential(nn.Linear(nt * d, d), nn.SiLU(), nn.Linear(d, 2 * d)), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d)), nn.Linear(2 * d, d), nn.Linear(d, 2); s.aux = None

    def ins(s, m, ok=None):                     # the instruction states (fixed template, always the first nt memory tokens) condition every action token; two pointer queries
        t = m[:, :s.nt].flatten(1); v = m[:, s.nt:]; l = s.pq(t).view(len(m), 2, -1) @ s.pk(v).transpose(1, 2) / m.shape[-1] ** .5; s.pa = l.detach().float().softmax(-1); f = l.float().softmax(-1).to(v.dtype) @ v; s.aux = s.po(f).float(); return (s.tx(t) + s.pv(f.flatten(1)))[:, None]     # (block, plate) attend to the image tokens

    def memory(s, h, vis, idx, n0):             # n0 = index of the first image token
        k = (idx - n0).clamp(0, NV - 1); return s.m(h) + s.vp[k] * vis[..., None]

    def te(s, t):
        f = torch.exp(-math.log(1e3) * torch.arange(32, device=t.device) / 32) * t[:, None] * 100; return s.t(torch.cat([f.sin(), f.cos()], -1))

    def forward(s, x, t, st, m, ok):
        y = torch.cat([s.st(st)[:, None], s.i(x)], 1) + s.p + s.te(t)[:, None] + s.ins(m)
        for b in s.b:
            y = b(y, m, ok)
        return s.o(s.n(y))[:, 1:]


class VLA(nn.Module):                           # the shared base policy; the methods below override parts of it
    EX, stage, comp, phases, K = 4, "S-train", False, (1.,), 6

    def __init__(s, lm, ids, ok, out=3):
        super().__init__(); s.lm = lm; s.register_buffer("ids", ids); s.register_buffer("iok", ok); s.n0 = ids.shape[1]; s.x = Expert(lm.D, out=out, nt=s.n0); s.build()

    def build(s):
        pass

    def params(s, ph):
        return [{"params": [p for n, p in s.named_parameters() if p.requires_grad and not n.startswith("lm.")], "lr": 3e-4}]

    def phase(s, ph):
        pass

    def seq(s, v, pr):                          # instruction tokens (left padded), then the image tokens
        B, n = len(v), v.shape[1]; return torch.cat([s.lm.emb(s.ids[pr]), v], 1), torch.cat([s.iok[pr], torch.ones(B, n, dtype=torch.bool, device=v.device)], 1), torch.cat([torch.zeros(B, s.n0, dtype=torch.bool, device=v.device), torch.ones(B, n, dtype=torch.bool, device=v.device)], 1)

    def mem(s, b):
        h, ok, vis, idx, _ = s.lm(*s.seq(b["v"], b["pr"])); return s.x.memory(h, vis, idx, s.n0), ok

    def flow(s, b, a, m):
        n = torch.randn_like(a); t = torch.rand(len(a), device=a.device) ** 1.5; w = t[:, None, None]; x = n * (1 - w) + a * w; return s.x(x, t, b["st"], *m), a - n, x, t

    def loss(s, b, ph):
        v, y, _, _ = s.flow(b, b["a"], s.mem(b)); return F.mse_loss(v, y)

    def sample(s, b, m, K=None):
        K = K or s.K; x = torch.randn(len(b["st"]), HZ, 3, device=dev, generator=s.gen)
        for i in range(K):
            x = x + s.x(x, torch.full((len(x),), i / K, device=dev), b["st"], *m).float() / K
        return x

    def reset(s):
        s.gen = torch.Generator(dev).manual_seed(5); s.kept, s.calls = [], 0

    def act(s, b):
        return s.sample(b, s.mem(b))


class SSM(nn.Module):                           # gated diagonal state-space layer (bidirectional) by FFT; not the selective scan of Mamba
    def __init__(s, d, n=16):
        super().__init__(); s.n, s.i, s.o = nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Linear(d, d); s.a = nn.Parameter(torch.rand(2, d, n) * 4 - 4); s.b = nn.Parameter(torch.randn(2, d, n) / n)

    def forward(s, x):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float(); L = x.shape[1]; u, g = s.i(s.n(x)).chunk(2, -1); t = torch.arange(L, device=x.device).float(); k = torch.einsum("adn,adnl->adl", s.b, torch.exp(-s.a.exp()[..., None] * t)); U = u.transpose(1, 2); c = lambda v, w: torch.fft.irfft(torch.fft.rfft(v, 2 * L) * torch.fft.rfft(w, 2 * L), 2 * L)[..., :L]; y = c(U, k[0]) + c(U.flip(-1), k[1]).flip(-1); return x + s.o(y.transpose(1, 2) * F.silu(g))


class RamExpert(Expert):                        # state-space fusion of text, image tokens inside a shrinking region around the predicted end point, and actions
    def __init__(s, D, d=384, L=4, out=3, nt=4):
        super().__init__(D, d, L, out, nt); s.b = nn.ModuleList(nn.Sequential(SSM(d), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))) for _ in range(6)); s.im = nn.Linear(2, d)

    def forward(s, x, t, st, m, ok):
        c = (st[:, :2] + STEP * x[..., :2].clamp(-1.5, 1.5).sum(1) * t[:, None]).clamp(-1, 1).detach(); r = 2.2 - 1.5 * t; a = (torch.arange(8, device=x.device) + .5) / 4 - 1; yy, xx = torch.meshgrid(a, a, indexing="ij"); d = torch.stack([xx, yy], -1).view(1, NV, 2) - c[:, None]; w = torch.sigmoid((r[:, None] - d.norm(dim=-1)) / .1)[..., None]; n = m.shape[1] - NV; v = (m[:, n:] + s.im(d)) * w; e = s.te(t)[:, None]; A = torch.cat([s.st(st)[:, None], s.i(x)], 1) + s.p + e + s.ins(m); y = torch.cat([A, m[:, :n] * ok[:, :n, None], v, A], 1)
        for f, g in s.b:
            y = f(y); y = y + g(y)
        return s.o(s.n(y))[:, -HZ:]


class FlowRAM(VLA):
    def build(s):
        s.x = RamExpert(s.lm.D, nt=s.n0)


class SARA(VLA):                                # up-training: a softmax policy first, then the language layers switch to linear attention and are tuned with it
    phases = (.5, .5)

    def phase(s, ph):
        s.lm.lin = ph == 1
        if ph:
            for n, p in s.lm.named_parameters():
                p.requires_grad_(".q." in n or ".k." in n or ".o." in n or n == "phi")

    def params(s, ph):
        return super().params(ph) + ([{"params": [p for p in s.lm.parameters() if p.requires_grad], "lr": 5e-5}] if ph else [])


class RetoVLA(VLA):                             # register tokens of a small visual adapter (normally thrown away) become extra keys / values of the action expert
    def build(s):
        d = s.lm.D; s.rg = nn.Parameter(torch.randn(8, d) * .02); s.ad = nn.TransformerEncoderLayer(d, 8, 2 * d, 0., batch_first=True, norm_first=True, activation="gelu"); s.pr, s.gate = nn.Linear(d, 384), nn.Parameter(torch.tensor(.1))

    def mem(s, b):
        m, ok = super().mem(b); z = s.ad(torch.cat([s.rg.expand(len(m), -1, -1), F.layer_norm(b["v"], b["v"].shape[-1:])], 1))[:, :8]; return torch.cat([m, s.gate.tanh() * s.pr(z)], 1), torch.cat([ok, ok.new_ones(len(m), 8)], 1)


class DPVLA(VLA):                               # System 2 = language model at low rate -> 4 latent tokens; System 1 = small CNN policy at high rate, direct regression
    EX = 2

    def build(s):
        d = 384; s.x = Expert(s.lm.D, nt=4); c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU()); s.cnn = nn.Sequential(c(5, 32), c(32, 64), c(64, 128), c(128, d)); s.lq = nn.Parameter(torch.randn(4, d) * .02); s.la = nn.ModuleList(Blk(d) for _ in range(2)); s.cp = nn.Parameter(torch.randn(64, d) * .02); s.aq = nn.Parameter(torch.randn(HZ, 3) * .5)

    def sys2(s, v, pr):
        m, ok = super().mem({"v": v, "pr": pr}); q = s.lq.expand(len(v), -1, -1)
        for l in s.la:
            q = l(q, m, ok)
        return q

    def sys1(s, b, z):
        x = b["im"].float() / 255; a = torch.linspace(-1, 1, x.shape[-1], device=x.device); g = torch.stack(torch.meshgrid(a, a, indexing="xy")).expand(len(x), -1, -1, -1); f = s.cnn(torch.cat([x * 2 - 1, g], 1)).flatten(2).transpose(1, 2) + s.cp; return s.x(s.aq.expand(len(x), -1, -1), torch.zeros(len(x), device=x.device), b["st"], torch.cat([z, f], 1), None)

    def loss(s, b, ph):
        o = torch.rand(len(b["v"]), 1, 1, device=dev) < .5; return F.l1_loss(s.sys1(b, s.sys2(torch.where(o, b["vp"], b["v"]), b["pr"])), b["a"])

    def act(s, b):
        if s.calls % 3 == 0:
            s.z = s.sys2(b["v"], b["pr"])
        s.calls += 1; return s.sys1(b, s.z).float()


class FreqPolicy(VLA):                          # one-step flow policy: end points predicted at two flow times must agree in the frequency domain
    K = 1

    def build(s):
        s.tx = copy.deepcopy(s.x).requires_grad_(False)

    def loss(s, b, ph):
        m = s.mem(b); a = b["a"]; n = torch.randn_like(a); t = torch.rand(len(a), device=dev) * .9; t = torch.where(torch.rand_like(t) < .3, 0. * t, t); u = t + .1; w, z = t[:, None, None], u[:, None, None]; v = s.x(n * (1 - w) + a * w, t, b["st"], *m); e = n * (1 - w) + a * w + (1 - w) * v
        with torch.no_grad():
            for p, q in zip(s.tx.parameters(), s.x.parameters()):
                p.lerp_(q, .005)
            x2 = n * (1 - z) + a * z; e2 = x2 + (1 - z) * s.tx(x2, u, b["st"], *m)
        f = lambda y: torch.view_as_real(torch.fft.rfft(y.float(), dim=1, norm="ortho")); d = (f(e) - f(e2)).pow(2).sum(-1); k = d.detach().mean((0, 2), keepdim=True); return F.mse_loss(v, a - n) + (d * (1 + k / k.mean().clamp(min=1e-6))).mean() / 2


class LAWM(VLA):                                # latent action chunks learned from frame pairs without action labels, then the expert is pretrained on them and tuned
    phases = (.2, .25, .55)

    def build(s):
        D, d = s.lm.D, 256; s.pj = nn.Linear(D, d); s.wp = nn.Parameter(torch.randn(2 * NV + HZ, d) * .02); T = lambda L: nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0., batch_first=True, norm_first=True, activation="gelu"), L, enable_nested_tensor=False); s.idm, s.fdm = T(2), T(2); s.zq = nn.Parameter(torch.randn(HZ, d) * .02); s.zo, s.zi, s.fo = nn.Linear(d, 3), nn.Linear(3, d), nn.Linear(d, D)

    def z(s, b):
        n = lambda v: F.layer_norm(v, v.shape[-1:]); h = s.idm(torch.cat([s.zq.expand(len(b["v"]), -1, -1), s.pj(n(b["v"])), s.pj(n(b["vn"]))], 1) + s.wp); return torch.tanh(s.zo(h[:, :HZ]))

    def phase(s, ph):
        if ph == 2:                             # new action input / output layers, trunk kept
            s.x.i.reset_parameters(); s.x.o.reset_parameters()

    def loss(s, b, ph):
        n = lambda v: F.layer_norm(v, v.shape[-1:])
        if ph == 0:
            z = s.z(b); h = s.fdm(torch.cat([s.zi(z), s.pj(n(b["v"]))], 1) + s.wp[:HZ + NV]); return F.mse_loss(n(b["v"]) + s.fo(h[:, HZ:]), n(b["vn"])) * 5
        a = b["a"]
        if ph == 1:
            with torch.no_grad():
                a = s.z(b).float()
        v, y, _, _ = s.flow(b, a, s.mem(b)); return F.mse_loss(v, y)


class QAIL(VLA):                                # full-precision policy -> quantisation-aware imitation (4-bit weights, 8-bit activations) + matching the full-precision outputs
    comp, phases = True, (.5, .5)

    def quant(s, on):
        for m in [*s.lm.modules(), *s.x.modules()]:
            if isinstance(m, Lin):
                m.q = on

    def phase(s, ph):
        if ph:
            s.x.aux = None; s.fp = [copy.deepcopy(s.x).requires_grad_(False), copy.deepcopy(s.lm)]; s.quant(True); s.ptq = True
            for n, p in s.lm.named_parameters():
                p.requires_grad_(n.startswith("L.") and ".n" not in n)

    def params(s, ph):
        return super().params(ph)[:1] + ([{"params": [p for p in s.lm.parameters() if p.requires_grad], "lr": 2e-5}] if ph else [])

    def named_parameters(s, *a, **k):
        return ((n, p) for n, p in super().named_parameters(*a, **k) if not n.startswith("fp"))

    def loss(s, b, ph):
        v, y, x, t = s.flow(b, b["a"], s.mem(b)); l = F.mse_loss(v, y)
        if ph:
            with torch.no_grad():
                h, ok, vis, idx, _ = s.fp[1](*s.seq(b["v"], b["pr"])); r = s.fp[0](x, t, b["st"], s.fp[0].memory(h, vis, idx, s.n0), ok)
            l = l + F.mse_loss(v, r)
        return l


def keep(vis, sc, k):                           # indices of all text tokens and of the k best image tokens, in order
    s = torch.where(vis, sc, torch.full_like(sc, 1e9)); return s.topk(int((~vis[0]).sum()) + k, 1)[1].sort(1)[0]


class FlashVLA(VLA):                            # training-free: image tokens kept by an SVD information-contribution score; steady motion reuses the last chunk
    comp = True

    def reset(s):
        super().reset(); s.on = getattr(s, "on", False); s.nk = getattr(s, "nk", NV // 2); s.last, s.lk, s.reuse, s.tot = None, None, 0, 0

    def act(s, b):
        if not s.on:
            return super().act(b)

        def pr(n, x, sc, vis):
            if n != 2:
                return None
            v = x[:, -NV:].float(); U, S, _ = torch.linalg.svd(v - v.mean(1, keepdim=True), full_matrices=False); c = torch.zeros_like(sc); c[:, -NV:] = (U[..., :8].abs() * S[:, None, :8]).sum(-1) / S[:, None, :8].sum(-1); a = sc.clone(); a = a / a[:, -NV:].amax(1, keepdim=True); return keep(vis, c / c.amax(1, keepdim=True) + a, s.nk)
        h, ok, vis, idx, _ = s.lm(*s.seq(b["v"], b["pr"]), prune=pr); s.kept.append(vis.float().sum(1).mean().item()); a = s.sample(b, (s.x.memory(h, vis, idx, s.n0), ok)); k = torch.zeros(len(a), s.n0 + NV, device=dev).scatter_(1, idx, 1.)[:, -NV:]
        if s.last is not None:                  # reuse: same direction, same gripper command, almost the same tokens -> second half of the old chunk (no expert call needed on a robot)
            o = s.last[:, 4:]; c = F.cosine_similarity(o[..., :2].sum(1), s.last[:, :4, :2].sum(1), dim=-1) > .98; q = ((o[..., 2] > 0) == (s.last[:, :4, 2] > 0)).all(1) & (((k * s.lk).sum(1) / s.nk) > .8) & (o[..., :2].norm(dim=-1).amin(1) > .5) & ~s.was; s.reuse += q.sum().item(); s.tot += len(q); a = torch.where(q[:, None, None], torch.cat([o, a[:, 4:]], 1), a); s.was = q
        else:
            s.was = torch.zeros(len(a), dtype=torch.bool, device=dev)
        s.last, s.lk = a, k; return a

    def info(s):
        return {"reused_chunks": s.reuse / max(1, s.tot)}


class SpecPrune(VLA):                           # static pruning before the first layers from the attention of the PREVIOUS inference + changed tokens, then dynamic pruning by layer
    comp = True

    def reset(s):
        super().reset(); s.on = getattr(s, "on", False); s.all = getattr(s, "all", False); s.g, s.pv = None, None

    def act(s, b):
        if not s.on:
            return super().act(b)
        x, ok, vis = s.seq(b["v"], b["pr"]); full = s.g is None; fine = True if full else bool((s.sp < .6).float().mean() > .5); T = x.shape[1]

        def pr(n, y, sc, vi):                   # action-aware controller: keep more tokens during slow, fine motion
            if n == 1 and not full:
                d = (b["v"] - s.pv).norm(dim=-1); z = torch.zeros(len(y), T, device=dev); z[:, -NV:] = s.g / s.g.amax(1, keepdim=True) + (d / d.amax(1, keepdim=True).clamp(min=1e-6)); s.ix = keep(vi, z, NV if s.all else 40 if fine else 28); return s.ix
            if n == 6 and not full:             # the first inference of an episode is complete: it provides the global information
                return keep(vi, sc / sc.amax(1, keepdim=True) + z0(vi), int(vi[0].sum()) if s.all else 28 if fine else 18)

        def z0(vi):                             # the same global information for the tokens that are left
            z = torch.zeros(len(x), T, device=dev); z[:, -NV:] = s.g / s.g.amax(1, keepdim=True); return z.gather(1, s.ix)
        h, ok, vis, idx, at = s.lm(x, ok, vis, prune=pr); s.kept.append(vis.float().sum(1).mean().item()); a = s.sample(b, (s.x.memory(h, vis, idx, s.n0), ok)); G = torch.zeros(len(x), T, device=dev).scatter_(1, idx[:, s.n0:], s.x.pa.amax(1))[:, -NV:]; s.g = G if full else torch.where(G > 0, G, s.g * .9); s.pv = b["v"]; s.sp = a[:, :4, :2].norm(dim=-1).mean(1); return a


class LightVLA(VLA):                            # learned queries pick image tokens with a hard Gumbel-softmax, trained with the action loss only; no fixed pruning ratio
    comp, phases, M = True, (.5, .5), NV

    def build(s):
        d = s.lm.D; o = nn.init.orthogonal_(torch.empty(NV, 128)); s.q, s.kp = nn.Parameter(o.clone()), nn.Parameter(o.clone()); s.tx, s.qv, s.k = nn.Linear(d, 128), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128)), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128)); s.on = False    # one query per image token, made from the token and the instruction; at the start every query prefers its own token
        for l in (s.tx, s.qv[1], s.k[1]):
            l.weight.data *= .012; l.bias.data.zero_()

    def phase(s, ph):
        s.on = ph == 1

    def params(s, ph):                          # the token selector has its own, slower group; its gradients are clipped apart from those of the policy
        sel = {id(p) for m in (s.tx, s.qv, s.k) for p in m.parameters()} | {id(s.q), id(s.kp)}; g = super().params(ph)[0]["params"]; s.split = True
        return [{"params": [p for p in g if id(p) not in sel], "lr": 3e-4}, {"params": [p for p in g if id(p) in sel], "lr": 1e-4}]

    def mem(s, b):
        if not s.on:
            return super().mem(b)
        e = s.lm.emb(s.ids[b["pr"]]); w = s.iok[b["pr"]][..., None]; q = F.normalize((s.q + s.qv(b["v"]) + s.tx(F.layer_norm((e * w).sum(1) / w.sum(1), e.shape[-1:]))[:, None]).float(), dim=-1); k = F.normalize((s.k(b["v"]) + s.kp).float(), dim=-1); l = (q @ k.transpose(1, 2)).float() * 6; o = F.gumbel_softmax(l, 1., hard=True) if s.training else F.one_hot(l.argmax(-1), NV).float(); v = o.to(b["v"].dtype) @ b["v"]; h, ok, vis, idx, _ = s.lm(*s.seq(v, b["pr"])); m = s.x.m(h); m = torch.cat([m[:, :s.n0], m[:, s.n0:] + o.to(m.dtype) @ s.x.vp], 1)
        if not s.training:
            s.kept.append((o.amax(1) > 0).float().sum(1).mean().item())
        return m, ok


class CronusVLA(VLA):                           # single-frame pretraining, then compact motion features of past frames from a first-in first-out queue join the decoder
    phases = (.4, .6)

    def build(s):
        d = 384; s.mq = nn.Parameter(torch.randn(4, d) * .02); s.mb = Blk(d); s.fp = nn.Parameter(torch.randn(2, 1, d) * .02); s.ph = 0; s.dl = nn.Linear(4, d)

    def phase(s, ph):
        s.ph = ph

    def feat(s, b, k):
        m, ok = VLA.mem(s, b); return m, ok, s.mb(s.mq.expand(len(m), -1, -1), m, ok) + s.fp[k]

    def loss(s, b, ph):
        m, ok, f = s.feat(b, 0)
        if ph:
            _, _, g = s.feat({"v": b["vp"], "pr": b["pr"]}, 1); m = torch.cat([m, f, g], 1); ok = torch.cat([ok, ok.new_ones(len(m), 8)], 1)
        v, y, _, _ = s.flow(b, b["a"], (m, ok)); return F.mse_loss(v, y)

    def reset(s):
        super().reset(); s.fifo = None

    def act(s, b):
        m, ok, f = s.feat(b, 0); g = f - s.fp[0] + s.fp[1]; p = g if s.fifo is None else s.fifo; s.fifo = g; return s.sample(b, (torch.cat([m, f, p], 1), torch.cat([ok, ok.new_ones(len(m), 8)], 1)))


class ReSET(VLA):                               # score network + reduction policy that first moves the scene to an anchor state, then the default policy
    phases = (1.,)

    def build(s):
        s.x2 = Expert(s.lm.D, nt=s.n0); s.sc = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 1)); s.sq = nn.Parameter(torch.randn(1, 384) * .02); s.sb = nn.ModuleList(Blk(384) for _ in range(2)); s.ss = nn.Linear(4, 384); s.on = True

    def score(s, m, ok, st):                    # 1 = the reduction policy is responsible: the plate is occupied or the other block is still in the gripper
        q = s.sq.expand(len(m), -1, -1) + s.ss(st)[:, None]
        for l in s.sb:
            q = l(q, m, ok)
        return s.sc(q)[:, 0, 0]

    def loss(s, b, ph):
        c = b["o"]; k = s.lm(*s.seq(b["v"], b["pr"])); h = s.lm(*s.seq(c["v"], c["pr"])); m1 = s.x.memory(k[0], k[2], k[3], s.n0), k[1]; v, y, _, _ = s.flow(b, b["a"], m1); l = F.mse_loss(v, y); x = s.x; s.x = s.x2; m2 = s.x.memory(h[0], h[2], h[3], s.n0), h[1]; v, y, _, _ = s.flow(c, c["a"], m2); s.x = x
        return l + F.mse_loss(v, y) + .5 * F.binary_cross_entropy_with_logits(torch.cat([s.score(s.x2.memory(k[0], k[2], k[3], s.n0), k[1], b["st"]), s.score(*m2, c["st"])]).float(), torch.cat([torch.zeros(len(m1[0]), device=dev), c["bl"]]))

    def act(s, b):
        h, ok, vis, idx, _ = s.lm(*s.seq(b["v"], b["pr"])); a = s.sample(b, (s.x.memory(h, vis, idx, s.n0), ok))
        if s.on:
            m = s.x2.memory(h, vis, idx, s.n0); x = s.x; s.x = s.x2; c = s.sample(b, (m, ok)); s.x = x; q = s.score(m, ok, b["st"]) > 0; s.kept.append(q.float().mean().item()); a = torch.where(q[:, None, None], c, a)
        return a


MO = {"flowram": FlowRAM, "sara": SARA, "retovla": RetoVLA, "dpvla": DPVLA, "freqpolicy": FreqPolicy, "reset": ReSET, "lawm": LAWM, "qail": QAIL, "flashvla": FlashVLA, "cronusvla": CronusVLA, "specprune": SpecPrune, "lightvla": LightVLA}


def pointer(net, b, l):                         # auxiliary loss: positions of the instructed block and plate, read from the two attended image tokens
    a = net.x.aux; o = l * 0
    if a is not None and "tg" in b:
        o = o + F.smooth_l1_loss(a, b["tg"].view(-1, 2, 2), beta=.1)
    if hasattr(net, "x2"):
        o = o + F.smooth_l1_loss(net.x2.aux, b["o"]["tg"].view(-1, 2, 2), beta=.1)
    return o


# ---------------------------------------------------------------- data, roll-out
def collect(n, g, eye, occ=False):              # noisy expert states: previous (4 steps ago), current and next (8 steps later) frame, action chunk
    out = []
    for _ in range(math.ceil(n / 200)):
        w = World(200, g, occ); T = torch.randint(0, 30, (200,), generator=g); f = w.clear if occ else w.expert; act = lambda: torch.where((occ and ~w.blocked() & (w.h != w.ob))[:, None], torch.cat([0 * w.e, -torch.ones(200, 1)], 1), f()) if occ else f(); S = torch.zeros(3, 200, 3, 128, 128); ch = torch.zeros(200, HZ, 3); st = torch.zeros(200, 4); bl = torch.zeros(200)
        for t in range(30 + HZ + 1):
            c = copy.copy(w); im = c.to_(dev).render().cpu()
            for k, d in enumerate((-4, 0, HZ)):
                m = t == (T + d).clamp(min=0); S[k][m] = im[m]
            m = t == T; w.b0 = torch.where(m[:, None, None], w.b, getattr(w, 'b0', w.b)); st[m] = w.state()[m]; bl[m] = (w.blocked() | (w.h == w.ob)).float()[m]; a = act(); q = (t >= T) & (t < T + HZ); ch[w.ix[q], (t - T)[q]] = a[q]; no = torch.randn(200, 2, generator=g) * .5 * (t < T).float()[:, None]; fl = (torch.rand(200, 1, generator=g) < .06) & (t < T)[:, None]; w.step(torch.cat([a[:, :2] + no, torch.where(fl, -a[:, 2:], a[:, 2:])], 1))
        v = [eye(S[k]).half().cpu() for k in ((0, 1, 2) if not occ else (1,))]; out.append(dict(v=v[1] if not occ else v[0], pr=w.pair(), st=st, a=ch, im=(F.interpolate(S[1], size=(64 * 2, 64 * 2)) * 255).byte(), bl=bl, tg=torch.cat([w.b0[w.ix, w.ob if occ else w.ti], w.anchor if occ else w.p[w.ix, w.tp]], 1), **({} if occ else dict(vp=v[0], vn=v[2]))))
    return {k: torch.cat([o[k] for o in out])[:n] for k in out[0]}


def path(n):
    return P.DATA / f"p11_vla2_{n}.pt"


def prep(n, eye):
    if not path(n).exists():
        g = torch.Generator().manual_seed(777); d = dict(a=collect(n, g, eye), o=collect(n // 2, g, eye, True)); t = path(n).with_suffix(f".{os.getpid()}"); torch.save(d, t); os.replace(t, path(n))


@torch.no_grad()
def roll(pol, eye, N=200, occ=False, T=48):
    ok, hist = [], None
    for c in range(math.ceil(N / 100)):
        w = World(100, torch.Generator().manual_seed(12345 + c), occ).to_(dev); pol.reset(); done = torch.zeros(100, dtype=torch.bool, device=dev); t = 0
        while t < T:
            im = w.render(); b = dict(v=eye(im), pr=w.pair(), st=w.state(), im=(im * 255).byte())
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                a = pol.act(b).float()
            for i in range(pol.EX):
                z = a[:, i].clone(); z[done] = torch.tensor([0., 0, -1], device=dev); w.step(z); done |= w.success(); t += 1
        ok.append(done.float())
    return torch.cat(ok)[:N].mean().item()


def chance(N=200):
    r = []
    for c in range(math.ceil(N / 100)):
        w = World(100, torch.Generator().manual_seed(12345 + c)); g = torch.Generator().manual_seed(c); bi, pi = torch.randint(0, 3, (100,), generator=g), torch.randint(0, 2, (100,), generator=g); done = torch.zeros(100, dtype=torch.bool)
        for _ in range(48):
            w.step(w.expert(bi, w.p[w.ix, pi])); done |= w.success()
        r.append(done.float())
    return torch.cat(r)[:N].mean().item()


def svlr(job, m, tok):                          # frozen modules only: language model parses, CLIPSeg localises, a scripted skill moves
    import transformers as T
    cp, cm = T.AutoProcessor.from_pretrained(CS), T.CLIPSegForImageSegmentation.from_pretrained(CS).to(dev).eval(); m = m.to(dev); ref = chance(); memo = {}

    def parse(i, j, what):
        if (i, j, what) not in memo:
            q = f"Instruction: put the {COL[i]} block on the {COL[j]} plate.\nThe colour of the {what} in the instruction is"; s = []
            for c in COL:
                x = torch.tensor([tok(q)["input_ids"] + tok(" " + c, add_special_tokens=False)["input_ids"]], device=dev); n = len(tok(" " + c, add_special_tokens=False)["input_ids"]); l = m(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, -n - 1:-1].float().log_softmax(-1); s.append(l.gather(1, x[0, -n:, None]).sum().item())
            memo[i, j, what] = max(range(6), key=lambda k: s[k])
        return memo[i, j, what]

    @torch.no_grad()
    def run():
        ok, E = [], []
        for c in range(2):
            w = World(100, torch.Generator().manual_seed(12345 + c)); im = w.render(); bp, pp = torch.zeros(100, 2), torch.zeros(100, 2); a = (torch.arange(352) + .5) * 2 / 352 - 1; yy, xx = torch.meshgrid(a, a, indexing="ij")
            for n in range(100):
                i, j = divmod(int(w.pair()[n]), 6); t = [f"a small {COL[parse(i, j, 'block')]} square block", f"a round {COL[parse(i, j, 'plate')]} plate"]; k = {q: v.to(dev) for q, v in cp.tokenizer(t, padding=True, return_tensors="pt").items()}; x = F.interpolate(im[n:n + 1], size=(352, 352), mode="bilinear"); x = (x - torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)) / torch.tensor([.229, .224, .225]).view(1, 3, 1, 1); h = cm(pixel_values=x.expand(2, -1, -1, -1).to(dev), **k).logits.float().cpu().view(2, 352, 352); h = F.avg_pool2d(h[None], 31, 1, 15, count_include_pad=False)[0].sigmoid()
                for q, r in zip(h, (bp, pp)):
                    z = q.flatten().argmax(); y0, x0 = yy.flatten()[z], xx.flatten()[z]; u = q * ((yy - y0) ** 2 + (xx - x0) ** 2 < .04) * (q > .5 * q.max()); r[n] = torch.stack([(u * xx).sum(), (u * yy).sum()]) / u.sum()
            E.append((bp - w.b[w.ix, w.ti]).norm(dim=-1)); done = torch.zeros(100, dtype=torch.bool)
            for _ in range(48):
                A = w.expert(goal=pp, bpos=bp); A[done] = torch.tensor([0., 0, -1]); w.step(A); done |= w.success()
            ok.append(done.float())
        return torch.cat(ok).mean().item(), torch.cat(E).median().item()
    a, e = run(); b, _ = run(); pa = sum(v == (k[0] if k[2] == "block" else k[1]) for k, v in memo.items()) / len(memo); job.res["criteria"] = {"metric_min": round(ref + .2, 4)}; job.res["baseline"] = ref; job.extra(repeat_success=b, median_block_error=e, colour_parse_accuracy=pa, simple_reference=ref, weights=[VL, CS]); job.finish(a, *(() if a == b else ("fail", "not_repeatable")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=["prep", "svlr", *MO]); ap.add_argument("--name", required=True); ap.add_argument("--minutes", type=float, default=15); ap.add_argument("--n", type=int, default=6000); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--neval", type=int, default=200); a = ap.parse_args(); M = MO.get(a.model); C = {"metric_min": 0.} if M is None else {"loss_drop": .8, "metric_min": 0.}

    def body(job):
        torch.manual_seed(P.SEED); m, tok = hf()
        if a.model == "svlr":
            return svlr(job, m, tok)
        eye = Eye(m).to(dev).eval().requires_grad_(False); prep(a.n, eye)
        if a.model == "prep":
            job.res["criteria"] = {}; job.finish(1.); return
        T = [tok(f"Task: put the {b} block on the {p} plate. Image:")["input_ids"] for b in COL for p in COL]; L = max(map(len, T)); ids = torch.tensor([[0] * (L - len(t)) + t for t in T]); ok = torch.tensor([[False] * (L - len(t)) + [True] * len(t) for t in T]); net = M(LM(m), ids, ok).to(dev); D = torch.load(path(a.n)); g = torch.Generator().manual_seed(P.SEED); th = a.model == "reset"; use = ["v", "pr", "st", "a", "tg"] + (["vp"] if a.model in ("dpvla", "cronusvla") else []) + (["vn"] if a.model == "lawm" else []) + (["im"] if a.model == "dpvla" else []); D["a"] = {k: v.to(dev) if k in ("v", "vp", "vn") else v for k, v in D["a"].items() if k in use}; D["o"] = {k: v.to(dev) if k == "v" else v for k, v in D["o"].items() if k in ("v", "pr", "st", "a", "bl", "tg")} if th else {}; del m
        pick = lambda d, n: (lambda i: {k: (v[i.to(v.device)].to(dev).float() if v.dtype in (torch.float16, torch.float32) else v[i.to(v.device)].to(dev)) for k, v in d.items()})(torch.randint(0, len(d["pr"]), (n,), generator=g)); job.extra(trained_params=sum(p.numel() for p in net.parameters() if p.requires_grad), base="SmolVLM-256M-Instruct (first 12 language layers, frozen) + flow-matching expert", light_reimplementation=True, seed=P.SEED, bs=a.bs, demos=a.n); ref = chance(); t0 = time.time(); st = 0; ex = {}
        for ph, fr in enumerate(M.phases):
            if ph and M.comp and a.model in ("qail", "lightvla"):
                net.eval(); ex["success_uncompressed"] = roll(net, eye, a.neval); net.train()
            net.phase(ph); net.train()
            if a.model == "qail" and ph:
                net.eval(); ex["success_post_training_quantisation"] = roll(net, eye, a.neval); net.train()
            pg = net.params(ph); opt = torch.optim.AdamW(pg, weight_decay=1e-4); l0 = [q["lr"] for q in opt.param_groups]; t1, n = time.time(), 0
            while time.time() - t1 < a.minutes * 60 * fr:
                z = (time.time() - t1) / (a.minutes * 60 * fr)
                for q, l in zip(opt.param_groups, l0):
                    q["lr"] = l * min(1., (n + 1) / 200) * (.52 + .48 * math.cos(math.pi * z))
                b = pick(D["a"], a.bs)
                if th:
                    b["o"] = pick(D["o"], a.bs)
                with torch.autocast(dev.type, dtype=torch.bfloat16):
                    l = net.loss(b, ph); l = l + pointer(net, b, l)
                opt.zero_grad(set_to_none=True); l.backward(); q = sum(nn.utils.clip_grad_norm_(u["params"], 1.) for u in pg) if getattr(net, "split", False) else nn.utils.clip_grad_norm_([p for u in pg for p in u["params"]], 1.)
                if not torch.isfinite(q):
                    job.finish(None, "fail", "non_finite_gradient"); return
                opt.step(); n += 1; st += 1
                if a.model != "lawm" or ph == 2:    # LAWM: the loss rule is applied to the action stage only
                    job.log_step(st, ph, l.item())
                if st % 500 == 0:
                    print(st, ph, round(l.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        net.eval(); tm = round((time.time() - t0) / 60, 1); torch.save({k: v.float() for k, v in net.state_dict().items() if a.model in ("sara", "qail") or not k.startswith("lm.")} if a.model not in ("sara", "qail") else {k: v.half() for k, v in net.state_dict().items() if not k.startswith("fp") and not k.startswith("lm.emb")}, job.dir / "model.pth"); kw = dict(occ=True, T=80) if th else {}; mn = ref + .2
        if a.model in ("flashvla", "specprune"):
            net.on = False; ex["success_uncompressed"] = roll(net, eye, a.neval); net.on = True
        if th:
            net.on = False; ref = roll(net, eye, a.neval, **kw); net.on = True; mn = ref + .2
        if a.model in ("flashvla", "specprune"):  # check of the pruning path itself: nothing is removed, so the success must stay about the same
            net.nk, net.all = NV, True; ex["success_pruning_path_keeping_all"] = roll(net, eye, a.neval); net.nk, net.all, net.kept = NV // 2, False, []
        v = roll(net, eye, a.neval, **kw)
        if M.comp:
            mn = max(mn, .9 * ex["success_uncompressed"])
        if net.kept:
            ex["reduction_policy_share" if th else "image_tokens_kept_of_64"] = sum(net.kept) / len(net.kept)
        if hasattr(net, "info"):
            ex.update(net.info())
        job.res["criteria"]["metric_min"] = round(mn, 4); job.res["baseline"] = ref; job.extra(simple_reference=ref, train_min=tm, **ex); job.finish(v)
    P.run_guarded(lambda: P.Job(a.name, "VLA", "S-infer" if M is None else "S-train", "success_rate", baseline=0., criteria=C), body)
