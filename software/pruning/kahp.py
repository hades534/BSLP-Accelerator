"""
KAHP pruning (paper Sec. III-B/C, Algorithm 1), generalized for N1 + N3.

Default settings (patterns=2, selector='l1', bp='mb', freeze_at=None) are the paper's method.

What happens on every forward pass of every Conv2d:
  1. Backward mask M_b (3×3 only): W_b = W ⊙ M_b, with M_b = the union of the candidate
     patterns. For P0/P1 the 4 edge weights are zeroed, and so are their gradients. For
     all six patterns M_b is all ones.
  2. Forward mask M_f:
       F = 1 (1×1) → N:M mask S (Eq. 2), top-N |w| in each group of M along C_in
       F = 9 (3×3) → the pattern chosen by the selector:
         l1       highest ℓ1 at every step (Eq. 4 for P0/P1)
         frozen   l1 until freeze_at, then fixed
         margin   switch only if the best pattern beats the current one by a factor 1+δ
         srste    l1, plus a decay pulling dropped weights towards zero
         random   random at the start, never changed
         learned  sampled from trained logits (Gumbel-softmax, straight-through)
         pieces   N7: each block (block_size output channels × one input channel) keeps 0-3 of
                  its family's pieces under a per-lane budget, by ℓ1 (select_pieces); frozen
                  from freeze_at on if given
         nested   N8: pieces for several budgets at once (select_nested). A smaller budget keeps a
                  prefix of each block's pieces at a larger one. set_level(i) picks the budget
     From freeze_at on, every mask is fixed, including the N:M masks.
  3. Forward  (Alg. 1 line 5):   OFM = conv(IFM, M_f ⊙ W_b)
     Backward (Alg. 1 line 11):  bp='mb': g^{l-1} = BP((M_b ⊙ W)^T, g^l) for 3×3, BP(W^T, g^l) for 1×1
                                 bp='mf': g^{l-1} = BP((M_f ⊙ W_b)^T, g^l) for both (as in run R5)
     Weight gradient: straight-through estimator (STE), so pruned weights keep learning.
     Weights are updated with Adam (line 13), in kaggle_runner.

Logits live in the selectors, not in the modules, so the model's parameters and state_dict
keys never change. Layers are converted in place, and the exported format stays the same.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

from pruning.patterns import (BLOCK_MASKS, PatternSet, block_kernel_masks, l1_scores, l1_share, select_l1,
                               select_nested, select_pieces)

# Paper Fig. 3 — row-major 3×3
P0 = torch.tensor([[1, 0, 0],
                   [0, 1, 0],
                   [0, 0, 1]], dtype=torch.float32)
P1 = torch.tensor([[0, 0, 1],
                   [0, 1, 0],
                   [1, 0, 0]], dtype=torch.float32)

SELECTORS = ('l1', 'frozen', 'margin', 'srste', 'random', 'learned', 'pieces', 'nested')
PIECE_COUNT = torch.tensor([bin(c & 7).count('1') for c in range(16)])   # pieces in each block code


class _KAHPConvFn(torch.autograd.Function):
    """
    Paper Alg. 1, lines 5 and 11.
      forward:  y = conv(x, w_bp ⊙ mask_f)
      backward: grad_x    = conv_input_grad(w_bp or w_bp ⊙ mask_f, g)
                grad_w    = conv_weight_grad(x, g)       (STE: passed straight to w_bp)
                grad_mask = grad_w ⊙ w_bp                (only when the mask needs a gradient)
    One aten.convolution_backward call computes grad_x and grad_w. A learned mask is 0/1 up
    to rounding (straight-through), so it is rounded to stay exactly hardware-legal.
    """

    @staticmethod
    def forward(ctx, x, w_bp, mask_f, stride, padding, dilation, groups, bp_mf):
        mask = mask_f.round()
        ctx.save_for_backward(x, w_bp, mask)
        ctx.conf = (stride, padding, dilation, groups, bp_mf)
        return F.conv2d(x, w_bp * mask, None, stride, padding, dilation, groups)

    @staticmethod
    def backward(ctx, g):
        x, w_bp, mask = ctx.saved_tensors
        stride, padding, dilation, groups, bp_mf = ctx.conf
        need_x, need_w, need_m = ctx.needs_input_grad[:3]
        grad_x, grad_w, _ = torch.ops.aten.convolution_backward(
            g, x, w_bp * mask if bp_mf else w_bp, None, list(stride), list(padding), list(dilation),
            False, [0, 0], groups, [need_x, need_w or need_m, False])
        grad_m = grad_w * w_bp if need_m else None
        return grad_x, grad_w if need_w else None, grad_m, None, None, None, None, None


@torch.no_grad()
def diagonal_mask(w):
    """Eq. 4. w: [Cout, Cin, 3, 3] -> (mask [Cout,Cin,3,3], pattern_idx [Cout,Cin], 1 = P1)."""
    imp_p0 = w[:, :, 0, 0].abs() + w[:, :, 2, 2].abs()
    imp_p1 = w[:, :, 0, 2].abs() + w[:, :, 2, 0].abs()
    use_p0 = imp_p0 > imp_p1                      # strict '>' as in Eq. 4
    p0 = P0.to(w.device, w.dtype)
    p1 = P1.to(w.device, w.dtype)
    mask = torch.where(use_p0[:, :, None, None], p0, p1)
    return mask, (~use_p0).long()


@torch.no_grad()
def nm_mask(w, N=2, M=4):
    """Eq. 2. w: [Cout, Cin, 1, 1] -> mask of the same shape (top-N |w| per group of M along Cin)."""
    Cout, Cin = w.shape[0], w.shape[1]
    pad = (-Cin) % M
    a = w.reshape(Cout, Cin).abs()
    if pad:
        a = torch.cat([a, a.new_full((Cout, pad), -1.0)], dim=1)   # padding is never selected
    g = a.view(Cout, -1, M)
    idx = g.topk(N, dim=-1).indices
    m = torch.zeros_like(g).scatter_(-1, idx, 1.0).view(Cout, -1)[:, :Cin]
    return m.reshape_as(w).to(w.dtype)


class _Selector:
    """Pattern choice of one 3×3 layer. `idx` holds the local index when it is stored, not recomputed."""

    def __init__(self, pset, kind, w, s):
        self.pset, self.kind, self.frozen, self.idx = pset, kind, False, None
        self.delta = s['margin_delta']
        self.tau, self.noise = s['tau_start'], 1.0
        self.logits = None
        K = len(pset)
        if kind == 'random':
            self.idx = torch.randint(K, w.shape[:2], generator=s['generator']).to(w.device)
        elif kind == 'margin':
            self.idx = select_l1(w, pset)
        elif kind == 'learned':
            if s['logit_init'] == 'l1':                            # post-train start
                share = l1_share(w, pset)
                init = s['logit_beta'] * (share - share.mean(dim=-1, keepdim=True))
            else:                                                  # train-time start
                init = 0.01 * torch.randn(*w.shape[:2], K, device=w.device, dtype=w.dtype)
            self.logits = nn.Parameter(init)

    @torch.no_grad()
    def current(self, w):
        """Local index [Co,Ci] that an evaluation pass would use."""
        if self.idx is not None:
            return self.idx
        return self.logits.argmax(dim=-1) if self.logits is not None else select_l1(w, self.pset)

    def freeze(self, w):
        self.idx = self.current(w)
        self.frozen = True

    def mask(self, w, training):
        masks = self.pset.masks.to(w.device, w.dtype)
        if training and not self.frozen:
            if self.logits is not None:
                return self._sample(masks)
            if self.kind == 'margin':
                with torch.no_grad():
                    s = l1_scores(w, self.pset)
                    best = select_l1(w, self.pset)
                    cur = s.gather(-1, self.idx.unsqueeze(-1)).squeeze(-1)
                    top = s.gather(-1, best.unsqueeze(-1)).squeeze(-1)
                    self.idx = torch.where(top > cur * (1 + self.delta), best, self.idx)
        return masks[self.current(w)]

    def _sample(self, masks):
        """Hard sample with a soft gradient. Noise scale 0 ends the sampling; temperature does not."""
        u = torch.rand_like(self.logits).clamp_min(1e-10)
        gumbel = -torch.log((-torch.log(u)).clamp_min(1e-10))
        y_soft = ((self.logits + self.noise * gumbel) / self.tau).softmax(dim=-1)
        y_hard = F.one_hot(y_soft.argmax(dim=-1), len(self.pset)).to(y_soft.dtype)
        y = y_hard - y_soft.detach() + y_soft
        return torch.einsum('oik,krc->oirc', y, masks)


class _PieceSelector:
    """
    N7 piece choice of one 3×3 layer, for one budget, or for several nested budgets (N8).
    `code` holds the block codes [L,Co/G,Ci] once frozen; `level` picks the budget in use.
    """

    def __init__(self, block_size, lanes, budgets, max_pieces):
        self.G, self.lanes, self.budgets, self.max_pieces = block_size, lanes, sorted(budgets), max_pieces
        self.frozen, self.code, self.logits, self.level = False, None, None, len(budgets) - 1
        self.version, self._cache = None, (None, None)

    @torch.no_grad()
    def all_levels(self, w):
        """Block codes for every budget, [L,Co/G,Ci]. Between KAHP.new_step() calls the result is cached,
        since every level of one N8 training step sees the same weights."""
        if self.code is not None:
            return self.code
        if self.version is not None and self._cache[0] == self.version:
            return self._cache[1]
        if len(self.budgets) == 1:
            code = select_pieces(w, self.G, self.lanes, self.budgets[0], self.max_pieces).unsqueeze(0)
        else:
            code = select_nested(w, self.G, self.lanes, self.budgets, self.max_pieces)
        self._cache = (self.version, code)
        return code

    def current(self, w):
        return self.all_levels(w)[self.level]

    def kernel_codes(self, w):
        """Block code of every kernel, [Co,Ci]."""
        return self.current(w).repeat_interleave(self.G, dim=0)

    def freeze(self, w):
        self.code = self.all_levels(w)
        self.frozen = True

    def mask(self, w, training):
        return block_kernel_masks(self.current(w), self.G).to(w.dtype)


class KAHPConv2d(nn.Conv2d):
    """Conv2d with KAHP masks. Existing nn.Conv2d modules are converted in place."""

    def forward(self, x):
        w = self.weight
        if self.kahp_kind == '3x3':
            w = w * self.kahp_bmask                          # M_b ⊙ W
            mask = self.kahp_sel.mask(w, self.training)      # M_f
        elif self.kahp_nm_fixed is not None:
            mask = self.kahp_nm_fixed
        else:
            mask = nm_mask(w, self.kahp_N, self.kahp_M)      # M_f = S (Eq. 2)
        self.kahp_last_mask = mask.detach()
        y = _KAHPConvFn.apply(x, w, mask, self.stride, self.padding, self.dilation, self.groups, self.kahp_bp_mf)
        return y if self.bias is None else y + self.bias.view(1, -1, 1, 1)


class KAHP:
    """
    Installs and manages KAHP masking on a model.

        kahp = KAHP(model, N=2, M=4)   # converts convs, zeroes what M_b removes
        ... call kahp.set_progress(fraction_of_training) once per epoch, and train ...
        masks = kahp.finalize()        # hard-applies M_f ⊙ W, returns export masks
    """

    def __init__(self, model, N=2, M=4, patterns=2, selector='l1', bp='mb', freeze_at=None, seed=0,
                 margin_delta=0.05, srste_lambda=2e-4, tau_start=5.0, tau_end=0.1,
                 noise_schedule=True, logit_init='zeros', logit_beta=5.0,
                 block_size=4, lanes=4, piece_budget=1.0, max_pieces=3, piece_budgets=(2 / 3, 1.0, 4 / 3)):
        if selector not in SELECTORS or bp not in ('mb', 'mf') or logit_init not in ('zeros', 'l1'):
            raise ValueError(f"Bad settings: selector={selector}, bp={bp}, logit_init={logit_init}")
        if selector == 'l1' and freeze_at is not None:
            raise ValueError("selector='l1' means no freezing; use selector='frozen'")
        if selector == 'frozen' and freeze_at is None:
            raise ValueError("selector='frozen' needs freeze_at")
        if selector in ('pieces', 'nested') and PatternSet(patterns).codes != list(range(6)):
            raise ValueError(f"selector='{selector}' uses the six patterns: give patterns=6")
        self.pieces = selector in ('pieces', 'nested')
        self.levels = sorted(piece_budgets) if selector == 'nested' else [piece_budget]
        self.level_codes = None
        self.model, self.N, self.M = model, N, M
        self.pset = PatternSet(patterns)
        self.selector, self.freeze_at = selector, freeze_at
        self.tau_start, self.tau_end, self.noise_schedule = tau_start, tau_end, noise_schedule
        self.frozen = False
        self.layers = OrderedDict()
        self._hooks = []
        settings = dict(margin_delta=margin_delta, tau_start=tau_start, logit_init=logit_init,
                        logit_beta=logit_beta, generator=torch.Generator().manual_seed(seed))
        for name, m in model.named_modules():
            if type(m) is not nn.Conv2d:
                continue
            if m.kernel_size == (3, 3):
                kind = '3x3'
            elif m.kernel_size == (1, 1):
                kind = '1x1'
            else:
                continue          # paper: larger kernels are decomposed into 3×3 first
            m.__class__ = KAHPConv2d
            m.kahp_kind, m.kahp_N, m.kahp_M = kind, N, M
            m.kahp_bp_mf, m.kahp_nm_fixed = (bp == 'mf'), None
            m.kahp_last_mask = None
            if kind == '3x3':
                m.register_buffer('kahp_bmask', self.pset.bmask.to(m.weight.device), persistent=False)
                with torch.no_grad():
                    m.weight.mul_(m.kahp_bmask)      # what M_b removes is exactly 0 from now on
                m.kahp_sel = (_PieceSelector(block_size, lanes, self.levels, max_pieces) if self.pieces
                              else _Selector(self.pset, selector, m.weight.detach(), settings))
            if selector == 'srste':
                self._hooks.append(m.weight.register_hook(
                    lambda g, m=m: g + srste_lambda * (1 - m.kahp_last_mask) * m.weight.detach()))
            self.layers[name] = m
        self._last_patterns = None
        self.set_progress(0.0)

    def _selectors(self):
        return [m.kahp_sel for m in self.layers.values() if m.kahp_kind == '3x3']

    def logit_parameters(self):
        """Trainable logits (empty unless selector='learned'). They get their own optimizer group."""
        return [s.logits for s in self._selectors() if s.logits is not None]

    def set_level(self, i):
        """N8: use budget self.levels[i] (sorted, smallest first) from the next forward pass on."""
        for s in self._selectors():
            s.level = i

    def new_step(self, step):
        """N8 training: the weights changed, so select again once and reuse it for every level of this step."""
        for s in self._selectors():
            s.version = step

    def set_progress(self, p):
        """p = fraction of training done. Drives the temperature and noise schedules and the frozen tail."""
        end = self.freeze_at if self.freeze_at else 1.0
        t = min(p / end, 1.0)
        for s in self._selectors():
            s.tau = self.tau_start * (self.tau_end / self.tau_start) ** t
            s.noise = 1.0 - t if self.noise_schedule else 1.0
        if self.freeze_at is not None and p >= self.freeze_at and not self.frozen:
            self.freeze()

    @torch.no_grad()
    def freeze(self):
        """Fix every mask from now on: the pattern of each 3×3 kernel and the N:M masks of 1×1 layers."""
        for m in self.layers.values():
            if m.kahp_kind == '3x3':
                m.kahp_sel.freeze(m.weight * m.kahp_bmask)
            else:
                m.kahp_nm_fixed = nm_mask(m.weight, self.N, self.M)
        self.frozen = True

    # ── diagnostics ────────────────────────────────────────────────────
    @torch.no_grad()
    def patterns(self):
        """Current pattern code of every 3×3 kernel, concatenated into one flat tensor.
        With pieces: the block code (0-15) of every kernel."""
        if self.pieces:
            return torch.cat([m.kahp_sel.kernel_codes(m.weight).flatten()
                              for m in self.layers.values() if m.kahp_kind == '3x3'])
        codes = torch.tensor(self.pset.codes)
        idx = [codes.to(m.weight.device)[m.kahp_sel.current(m.weight * m.kahp_bmask)].flatten()
               for m in self.layers.values() if m.kahp_kind == '3x3']
        return torch.cat(idx) if idx else torch.zeros(0)

    @torch.no_grad()
    def pattern_usage(self):
        """Number of kernels on each candidate, in the order of pset.codes.
        With pieces: number of kernels keeping 0, 1, 2 and 3 pieces."""
        p = self.patterns()
        if self.pieces:
            n = PIECE_COUNT.to(p.device)[p]
            return [int((n == k).sum()) for k in range(4)]
        return [int((p == c).sum()) for c in self.pset.codes]

    @torch.no_grad()
    def logit_confidence(self):
        """Mean top-pattern probability without noise, or NaN when there are no logits. Chance is 1/K."""
        logits = self.logit_parameters()
        if not logits:
            return float('nan')
        return torch.cat([x.softmax(dim=-1).amax(dim=-1).flatten() for x in logits]).mean().item()

    @torch.no_grad()
    def pattern_stats(self):
        """(fraction of kernels not on the first candidate, fraction whose pattern flipped since the last call).
        For P0/P1 the first number is the fraction on P1. With pieces it is the mean number of pieces per kernel."""
        p = self.patterns()
        flip = float('nan')
        if self._last_patterns is not None and self._last_patterns.numel() == p.numel():
            flip = (p != self._last_patterns).float().mean().item()
        self._last_patterns = p.clone()
        if self.pieces:
            return PIECE_COUNT.to(p.device)[p].float().mean().item(), flip
        return (p != self.pset.codes[0]).float().mean().item(), flip

    # ── end of training ────────────────────────────────────────────────
    @torch.no_grad()
    def finalize(self):
        """
        Compute the final masks, zero the pruned weights (M_f ⊙ W), and restore
        plain nn.Conv2d. Returns (column_masks {name: [Cout,Cin,3,3]},
        nm_masks {name: [Cout,Cin]}, pattern_indices {name: [Cout,Cin]} as pattern codes, or as
        block codes with pieces), which is the format step3_export_for_hardware expects.
        With nested budgets (N8) the weights and outputs are those of the largest budget, and
        self.level_codes {name: [L,Cout,Cin]} keeps the kernel codes of every budget.
        """
        if self.pieces:
            self.set_level(len(self.levels) - 1)
            self.level_codes = {}
        for h in self._hooks:
            h.remove()
        column_masks, nm_masks, pattern_indices = {}, {}, {}
        codes = torch.tensor(self.pset.codes)
        for name, m in self.layers.items():
            if m.kahp_kind == '3x3':
                w = m.weight * m.kahp_bmask
                if self.pieces:
                    mask = m.kahp_sel.mask(w, False)
                    pattern_indices[name] = m.kahp_sel.kernel_codes(w).cpu()
                    self.level_codes[name] = m.kahp_sel.all_levels(w).repeat_interleave(m.kahp_sel.G, dim=1).cpu()
                else:
                    idx = m.kahp_sel.current(w)
                    mask = self.pset.masks.to(w.device, w.dtype)[idx]
                    pattern_indices[name] = codes[idx.cpu()]
                m.weight.copy_(w * mask)
                column_masks[name] = mask.cpu()
                del m._buffers['kahp_bmask']
                del m.kahp_sel
            else:
                mask = m.kahp_nm_fixed if m.kahp_nm_fixed is not None else nm_mask(m.weight, self.N, self.M)
                m.weight.mul_(mask)
                nm_masks[name] = mask.view(mask.shape[0], mask.shape[1]).cpu()
            m.__class__ = nn.Conv2d
            for a in ('kahp_kind', 'kahp_N', 'kahp_M', 'kahp_bp_mf', 'kahp_nm_fixed', 'kahp_last_mask'):
                delattr(m, a)
        return column_masks, nm_masks, pattern_indices


@torch.no_grad()
def check_kahp_structure(model, N=2, M=4, patterns=2):
    """Verify a finalized model: every 3×3 kernel fits one candidate pattern, and ≤N nonzeros per M-group in 1×1."""
    masks = PatternSet(patterns).masks
    bad = []
    for name, m in model.named_modules():
        if not isinstance(m, nn.Conv2d):
            continue
        w = m.weight
        if m.kernel_size == (3, 3):
            nz = (w != 0).float().unsqueeze(2)                     # [Co,Ci,1,3,3]
            fits = (nz * (1 - masks.to(w.device, w.dtype))).sum(dim=(3, 4)) == 0
            if not bool(fits.any(dim=2).all()):
                bad.append(f"{name}: kernel off every allowed pattern")
        elif m.kernel_size == (1, 1):
            Cout, Cin = w.shape[0], w.shape[1]
            if Cin % M == 0:
                cnt = (w.view(Cout, Cin // M, M) != 0).sum(-1)
                if bool((cnt > N).any()):
                    bad.append(f"{name}: N:M group with more than {N} nonzeros")
    return bad


@torch.no_grad()
def check_pieces_structure(model, pattern_indices, block_size=4, lanes=4, budget=1.0, max_pieces=3):
    """Verify a finalized N7 model: one code per block, every kernel inside its block's pieces, at most
    max_pieces per block, and round(budget × channels) pieces in every (output block, lane)."""
    bad = []
    for name, m in model.named_modules():
        if not (isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3)):
            continue
        code = pattern_indices[name]
        Co, Ci = code.shape
        blocks = code.view(Co // block_size, block_size, Ci)
        if not bool((blocks == blocks[:, :1]).all()):
            bad.append(f"{name}: kernels of one block have different codes")
            continue
        nz = (m.weight.detach().cpu() != 0).float()
        if bool((nz * (1 - BLOCK_MASKS[code])).sum() > 0):
            bad.append(f"{name}: weight outside its block's pieces")
        n = PIECE_COUNT[blocks[:, 0]]
        if bool((n > max_pieces).any()):
            bad.append(f"{name}: more than {max_pieces} pieces in a block")
        for lane in range(lanes):
            ch = list(range(lane, Ci, lanes))
            if ch and not bool((n[:, ch].sum(1) == round(budget * len(ch))).all()):
                bad.append(f"{name}: lane {lane} misses its budget")
    return bad


def n8_index_bits(level_codes, block_size, lanes, budgets):
    """
    3×3 index bits of an N8 model in the two candidate formats (plan Phase R3):
      a) one code per block naming its family, its piece order and its piece count at every budget;
         bits = log2 of the number of distinct nested piece sequences, rounded up
      b) per (output block, lane), a job list in rank order: one job per piece at the largest budget,
         each the channel's position in the lane plus a 3-bit route. A budget runs a prefix of the list.
    Returns dict(a=bits, b=bits, a_bits_per_block=...).
    """
    from itertools import permutations, product
    from math import ceil, log2
    from pruning.patterns import FAMILIES
    L = len(budgets)
    states = set()
    for f, order in product(range(2), permutations(range(3))):
        for ks in product(range(4), repeat=L):
            if list(ks) == sorted(ks):
                states.add(tuple(frozenset(FAMILIES[f][c] for c in order[:k]) for k in ks))
    per_block = ceil(log2(len(states)))
    a = b = 0
    for codes in level_codes.values():
        Co, Ci = codes.shape[1:]
        a += (Co // block_size) * Ci * per_block
        top = PIECE_COUNT[codes[-1, ::block_size]]                       # [Ob,Ci] pieces at the largest budget
        for lane in range(lanes):
            ch = list(range(lane, Ci, lanes))
            if ch:
                b += int(top[:, ch].sum()) * (ceil(log2(len(ch))) + 3)
    return dict(a=a, b=b, a_bits_per_block=per_block)
