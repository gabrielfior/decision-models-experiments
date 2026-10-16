"""Single-box (Option 1 / H1) model: image + query -> exactly one box + confidence, one forward pass, no text generation.

Qwen3-VL-2B-Instruct trunk (vision tower frozen, LoRA r32/a64 on LM + merger), prompt = image + "Locate: {query}" + a [BOX] token
(<|box_start|>, already in the vocab). Hidden state of the LAST position (left padding asserted) -> LayerNorm -> MLP -> 4 sigmoids
(l,t,r,b as fractions); second MLP on the DETACHED hidden state predicts logit(IoU) of the DETACHED predicted box (= confidence).
`--layers 16` truncates the LM to its first 16 layers (late-cut compatible with the 16-layer decider torso); no LM head is used.
"""
import json, math, os, random
import torch, torch.nn as nn, torch.nn.functional as F

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
LM_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)"
MERGER_TARGETS = r".*visual\.merger\.linear_fc[12]"
BOX_TOKEN = "<|box_start|>"


QUERY_FIRST = False   # dense head: query BEFORE the image so every image token sees it


def prompt_text(query):
    if QUERY_FIRST:
        return (f"<|im_start|>user\nLocate: {query}\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
                f"<|im_start|>assistant\n{BOX_TOKEN}")
    return (f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Locate: {query}<|im_end|>\n"
            f"<|im_start|>assistant\n{BOX_TOKEN}")


def fit_image(im, maxside, up=False):
    """Longest side <= maxside, both sides multiples of 32 (patch16 x merge2); aspect ratio kept up to rounding."""
    w, h = im.size
    s = maxside / max(w, h) if up else min(1.0, maxside / max(w, h))
    nw, nh = max(64, round(w * s / 32) * 32), max(64, round(h * s / 32) * 32)
    return im.convert("RGB").resize((nw, nh)) if (nw, nh) != (w, h) else im.convert("RGB")


# ---------------- boxes ----------------
def sort_box(b):
    l, r = torch.minimum(b[..., 0], b[..., 2]), torch.maximum(b[..., 0], b[..., 2])
    t, d = torch.minimum(b[..., 1], b[..., 3]), torch.maximum(b[..., 1], b[..., 3])
    return torch.stack([l, t, r, d], -1)


def iou_giou(a, b, eps=1e-7):
    ix1, iy1 = torch.maximum(a[..., 0], b[..., 0]), torch.maximum(a[..., 1], b[..., 1])
    ix2, iy2 = torch.minimum(a[..., 2], b[..., 2]), torch.minimum(a[..., 3], b[..., 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    aa = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]); ab = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = aa + ab - inter + eps
    iou = inter / union
    cx1, cy1 = torch.minimum(a[..., 0], b[..., 0]), torch.minimum(a[..., 1], b[..., 1])
    cx2, cy2 = torch.maximum(a[..., 2], b[..., 2]), torch.maximum(a[..., 3], b[..., 3])
    c = (cx2 - cx1) * (cy2 - cy1) + eps
    return iou, iou - (c - union) / c


class Heads(nn.Module):
    """mode 'reg': MLP -> 4 sigmoids. mode 'bins': per-edge softmax over K bins, box = expected value, conf head also sees the
    probability mass within +-MASS_W of each expected edge. IoU/conf head always sees DETACHED inputs."""
    MASS_W = 0.025

    def __init__(self, d, hid=512, mode="reg", K=1000):
        super().__init__()
        self.mode, self.K = mode, K
        self.norm = nn.LayerNorm(d)
        if mode == "reg":
            self.box = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 4))
            extra = 0
        else:
            self.box = nn.Sequential(nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, 4 * K))
            self.register_buffer("centers", (torch.arange(K).float() + 0.5) / K)
            extra = 4
        self.conf = nn.Sequential(nn.Linear(d + extra, hid // 2), nn.GELU(), nn.Linear(hid // 2, 1))

    def forward(self, h):
        h = self.norm(h.float())
        if self.mode == "reg":
            box = sort_box(torch.sigmoid(self.box(h)))
            return dict(box=box, conf_logit=self.conf(h.detach()).squeeze(-1))
        z = self.box(h).view(-1, 4, self.K)
        p = torch.softmax(z, -1)
        ev = (p * self.centers).sum(-1)
        mass = (p * ((self.centers[None, None] - ev[..., None]).abs() <= self.MASS_W)).sum(-1)
        cl = self.conf(torch.cat([h.detach(), mass.detach()], -1)).squeeze(-1)
        return dict(box=sort_box(ev), conf_logit=cl, logits=z, ev=ev, mass=mass)


class DenseHeads(nn.Module):
    """Option 3: pointer over image tokens (query vector from the last [BOX] position) + per-token ltrb regression + per-token IoU.
    box = ltrb at argmax token; confidence = peak softmax mass x predicted IoU at that token."""
    mode = "dense"

    def __init__(self, d, hid=512, dk=256):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, dk); self.k = nn.Linear(d, dk)
        self.pos = nn.Sequential(nn.Linear(4, dk), nn.GELU(), nn.Linear(dk, dk))
        self.f_h = nn.Linear(d, hid); self.f_q = nn.Linear(dk, hid)
        self.reg = nn.Sequential(nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 4))
        self.iou = nn.Sequential(nn.Linear(hid, hid // 2), nn.GELU(), nn.Linear(hid // 2, 1))
        self.scale = dk ** -0.5

    def forward(self, h_last, h_img, mask, cent):
        """h_last [B,d]; h_img [B,N,d]; mask [B,N] bool; cent [B,N,2] token centers (x,y) fractions."""
        hl, hi = self.norm(h_last.float()), self.norm(h_img.float())
        q = self.q(hl)
        pos = self.pos(torch.cat([cent, torch.sin(cent * 3.1416)], -1))
        k = self.k(hi) + pos
        logits = ((k * q[:, None]).sum(-1) * self.scale).masked_fill(~mask, -1e4)
        f = self.f_h(hi) + self.f_q(q)[:, None]
        dist = torch.sigmoid(self.reg(f))                       # l,t,r,b distances (fractions)
        boxes = torch.stack([cent[..., 0] - dist[..., 0], cent[..., 1] - dist[..., 1], cent[..., 0] + dist[..., 2], cent[..., 1] + dist[..., 3]], -1).clamp(0, 1)
        iou_logit = self.iou(f.detach()).squeeze(-1)
        p = torch.softmax(logits, -1)
        idx = logits.argmax(-1)
        ar = torch.arange(len(idx), device=idx.device)
        peak = p[ar, idx]
        return dict(box=boxes[ar, idx], conf_logit=iou_logit[ar, idx], conf_prob=peak * torch.sigmoid(iou_logit[ar, idx]), mass=peak[:, None],
                    logits=logits, boxes_tok=boxes, iou_tok=iou_logit, cent=cent, mask=mask, idx=idx)


def dense_loss(out, gt, w=(5.0, 2.0, 1.0)):
    cent, mask, logits = out["cent"], out["mask"], out["logits"]
    gc = torch.stack([(gt[:, 0] + gt[:, 2]) / 2, (gt[:, 1] + gt[:, 3]) / 2], -1)
    bw, bh = (gt[:, 2] - gt[:, 0]), (gt[:, 3] - gt[:, 1])
    sx, sy = (0.15 * bw).clamp(min=0.03), (0.15 * bh).clamp(min=0.03)
    t = torch.exp(-0.5 * (((cent[..., 0] - gc[:, None, 0]) / sx[:, None]) ** 2 + ((cent[..., 1] - gc[:, None, 1]) / sy[:, None]) ** 2)) * mask
    t = t / t.sum(-1, keepdim=True).clamp(min=1e-9)
    ce = -(t * torch.log_softmax(logits, -1)).sum(-1).mean()
    g = gt[:, None].expand_as(out["boxes_tok"])
    iou_t, giou_t = iou_giou(out["boxes_tok"], g)
    reg = (t * (w[0] * (out["boxes_tok"] - g).abs().sum(-1) / 4 + w[1] * (1 - giou_t))).sum(-1).mean()
    lc_tok = (t * F.binary_cross_entropy_with_logits(out["iou_tok"], iou_t.detach(), reduction="none")).sum(-1).mean()
    ar = torch.arange(len(gt), device=gt.device)
    iou_sel, _ = iou_giou(out["box"], gt)
    lc_sel = F.binary_cross_entropy_with_logits(out["conf_logit"], iou_sel.detach())
    tot = ce + reg + w[2] * (lc_tok + lc_sel)
    return tot, dict(ce=float(ce), reg=float(reg), conf=float(lc_sel), iou=float(iou_sel.mean()), top1=float((t[ar, out["idx"]] > 0.5 * t.max(-1).values).float().mean()))


def sb_loss(out, gt, w=(5.0, 2.0, 1.0), sigma=0.005, ce_w=1.0):
    if "boxes_tok" in out:
        return dense_loss(out, gt, w)
    box, conf_logit = out["box"], out["conf_logit"]
    l1 = F.l1_loss(box, gt)
    iou, giou = iou_giou(box, gt)
    lg = (1 - giou).mean()
    lc = F.binary_cross_entropy_with_logits(conf_logit, iou.detach())
    tot = w[0] * l1 + w[1] * lg + w[2] * lc
    parts = dict(l1=float(l1), giou=float(lg), conf=float(lc), iou=float(iou.mean()))
    if "logits" in out:
        c = torch.arange(out["logits"].shape[-1], device=gt.device).float().add(0.5) / out["logits"].shape[-1]
        tgt = torch.exp(-0.5 * ((c[None, None] - gt[..., None]) / sigma) ** 2)
        tgt = tgt / tgt.sum(-1, keepdim=True).clamp(min=1e-9)
        ce = -(tgt * torch.log_softmax(out["logits"], -1)).sum(-1).mean()
        tot = tot + ce_w * ce
        parts["ce"] = float(ce)
    return tot, parts


# ---------------- model ----------------
class SBModel(nn.Module):
    def __init__(self, trunk, heads, tok, layers, image_id=0, merge=2):
        super().__init__()
        self.trunk, self.heads, self.tok, self.layers, self.image_id, self.merge = trunk, heads, tok, layers, image_id, merge

    def inner(self):
        m = self.trunk
        return m.get_base_model().model if hasattr(m, "get_base_model") else m.model

    def forward(self, batch):
        assert self.tok.padding_side == "left"
        am = batch["attention_mask"]
        assert bool(am[:, -1].all()), "last position must be a real token (LEFT padding)"
        out = self.inner()(**batch, use_cache=False)
        hs = out.last_hidden_state
        if self.heads.mode != "dense":
            return self.heads(hs[:, -1])
        ids, grid = batch["input_ids"], batch["image_grid_thw"]
        sm = self.merge
        gh, gw = (grid[:, 1] // sm).tolist(), (grid[:, 2] // sm).tolist()
        N = max(a * b for a, b in zip(gh, gw))
        B, d = hs.shape[0], hs.shape[-1]
        h_img = hs.new_zeros(B, N, d); mask = torch.zeros(B, N, dtype=torch.bool, device=hs.device); cent = torch.zeros(B, N, 2, device=hs.device)
        for b in range(B):
            pos = (ids[b] == self.image_id).nonzero().squeeze(-1)
            n = gh[b] * gw[b]
            assert len(pos) == n, (len(pos), n)
            h_img[b, :n] = hs[b, pos]; mask[b, :n] = True
            r, c = torch.arange(n, device=hs.device) // gw[b], torch.arange(n, device=hs.device) % gw[b]
            cent[b, :n, 0] = (c + 0.5) / gw[b]; cent[b, :n, 1] = (r + 0.5) / gh[b]
        return self.heads(hs[:, -1], h_img, mask, cent)


def load(device, layers=0, rank=32, alpha=64, dropout=0.0, adapter=None, model_id=MODEL, train=True, head="reg"):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    base = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16)
    lm = base.model.language_model
    if layers and layers < len(lm.layers):
        lm.layers = lm.layers[:layers]
        base.config.text_config.num_hidden_layers = layers
        lm.config.num_hidden_layers = layers
    base.lm_head = nn.Identity()
    for p in base.parameters():
        p.requires_grad_(False)
    if adapter:
        trunk = PeftModel.from_pretrained(base, adapter, is_trainable=train)
    else:
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                         target_modules="(" + LM_TARGETS + ")|(" + MERGER_TARGETS + ")")
        trunk = get_peft_model(base, cfg)
    d = base.config.text_config.hidden_size
    global QUERY_FIRST
    QUERY_FIRST = head == "dense"
    heads = DenseHeads(d) if head == "dense" else Heads(d, mode=head)
    if adapter and os.path.exists(os.path.join(adapter, "..", "heads.pt")):
        heads.load_state_dict(torch.load(os.path.join(adapter, "..", "heads.pt"), map_location="cpu"))
    model = SBModel(trunk, heads, proc.tokenizer, layers or len(lm.layers), base.config.image_token_id, base.config.vision_config.spatial_merge_size).to(device)
    heads.float()
    ids = proc.tokenizer(BOX_TOKEN, add_special_tokens=False)["input_ids"]
    assert len(ids) == 1, f"{BOX_TOKEN} must be a single token, got {ids}"
    return proc, model


def encode(proc, items, maxside, up=False):
    """items: list of (PIL image, query). Left-padded batch (padding side re-asserted on every call)."""
    proc.tokenizer.padding_side = "left"
    ims = [fit_image(im, maxside, up) for im, _ in items]
    enc = proc(text=[prompt_text(q) for _, q in items], images=ims, return_tensors="pt", padding=True)
    assert proc.tokenizer.padding_side == "left"
    assert bool(enc["attention_mask"][:, -1].all())
    return enc


# ---------------- scoring (own minimal scorer) ----------------
def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]; neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, l in zip(ranks, labels) if l)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ece(conf, correct, bins=10):
    n, e = len(conf), 0.0
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if (b / bins <= c < (b + 1) / bins) or (b == bins - 1 and c == 1.0)]
        if idx:
            e += len(idx) / n * abs(sum(conf[i] for i in idx) / len(idx) - sum(correct[i] for i in idx) / len(idx))
    return e


def np_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def metrics(rows):
    """rows: dicts with iou, confidence."""
    n = len(rows)
    if not n:
        return {}
    ious = [r["iou"] for r in rows]; conf = [r["confidence"] for r in rows]; ok = [i >= 0.5 for i in ious]
    return dict(n=n, acc50=sum(ok) / n, acc75=sum(i >= 0.75 for i in ious) / n, miou=sum(ious) / n,
                auroc=auroc(conf, ok), ece=ece(conf, [float(o) for o in ok]), mean_conf=sum(conf) / n)


def score_preds(preds, gts, src_of=None):
    """preds: {id: {box, confidence}} ; gts: {id: box}. Boxes fractions ltrb. Returns overall + per-source metrics."""
    rows = []
    for k, g in gts.items():
        p = preds.get(k)
        rows.append(dict(id=k, src=(src_of or {}).get(k, k.split("|")[0].split(":")[0]),
                         iou=np_iou(p["box"], g) if p else 0.0, confidence=p["confidence"] if p else 0.0))
    out = {"all": metrics(rows)}
    for s in sorted({r["src"] for r in rows}):
        out[s] = metrics([r for r in rows if r["src"] == s])
    return out
