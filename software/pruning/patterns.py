"""
3×3 kernel pattern definitions for N1 (NOVELTY_PLAN_README.md, Step 2.1).

ROUTES[k][c] is the kernel row kept in column c by pattern k, which is also the
IFM row read by PE_(c+1) through the line switch. P0 and P1 are the paper's
diagonals. P0 must stay the identity route, because 1×1 mode forces pattern 0.
"""

from itertools import combinations, product
from math import ceil, log2

import torch

ROUTES = [(0, 1, 2),      # P0  top, middle, bottom
          (2, 1, 0),      # P1  bottom, middle, top
          (0, 2, 1),      # P2  top, bottom, middle
          (1, 0, 2),      # P3  middle, top, bottom
          (1, 2, 0),      # P4  middle, bottom, top
          (2, 0, 1)]      # P5  bottom, top, middle


def route_mask(route):
    """(row of col 0, row of col 1, row of col 2) -> binary [3,3] mask."""
    m = torch.zeros(3, 3)
    for c, r in enumerate(route):
        m[r, c] = 1.0
    return m


PATTERNS = torch.stack([route_mask(r) for r in ROUTES])       # [6,3,3]


def one_per_column_patterns():
    """All 27 patterns with one weight per column (what three row muxes can run), [27,3,3]."""
    return torch.stack([route_mask(r) for r in product(range(3), repeat=3)])


def all_3_weight_patterns():
    """All 84 ways to keep 3 of 9 positions, row-major, [84,3,3]."""
    masks = torch.zeros(84, 9)
    for i, pos in enumerate(combinations(range(9), 3)):
        masks[i, list(pos)] = 1.0
    return masks.view(84, 3, 3)


# Codes 0-5 are P0-P5. Codes 6-26 are the other one-per-column patterns (control run only).
ALL_ROUTES = ROUTES + [r for r in product(range(3), repeat=3) if r not in ROUTES]


class PatternSet:
    """
    A set of candidate patterns, given as 2, 4, 6, 27 or an explicit list of codes.
      codes     code of each candidate; a kernel's local index k has code codes[k]
      masks     [K,3,3] candidate masks
      bits      index bits per kernel
      bmask     [3,3] union of the candidates (the backward mask M_b)
      score     [K,9] positions counted in the ℓ1 score. Positions common to every
                candidate cannot affect the choice and are left out, so two patterns
                match Eq. 4 exactly.
    """

    def __init__(self, spec=2):
        if spec == 4:
            raise ValueError("Give the four patterns as a list of codes (see premise_check.py)")
        codes = list(range(spec)) if isinstance(spec, int) else list(spec)
        if len(codes) < 2 or len(set(codes)) != len(codes) or not set(codes) <= set(range(27)):
            raise ValueError(f"Bad pattern set: {spec}")
        self.codes = codes
        self.masks = torch.stack([route_mask(ALL_ROUTES[c]) for c in codes])
        self.bits = ceil(log2(len(codes)))
        total = self.masks.sum(dim=0)
        self.bmask = (total > 0).float()
        self.score = (self.masks * (total < len(codes)).float()).flatten(1)

    def __len__(self):
        return len(self.codes)


@torch.no_grad()
def l1_scores(w, pset):
    """w [Co,Ci,3,3] -> ℓ1 score [Co,Ci,K], without the common positions."""
    return w.abs().flatten(2) @ pset.score.to(w.device, w.dtype).T


@torch.no_grad()
def select_l1(w, pset):
    """Local index [Co,Ci] of the highest score. Ties go to the highest index (strict '>' in Eq. 4)."""
    s = l1_scores(w, pset)
    best = s.max(dim=-1, keepdim=True).values
    return ((s == best).long() * torch.arange(len(pset), device=w.device)).max(dim=-1).values


@torch.no_grad()
def l1_share(w, pset):
    """Share of each kernel's total ℓ1 kept by each candidate, [Co,Ci,K]. Does not depend on weight scale."""
    a = w.abs().flatten(2)
    kept = a @ pset.masks.flatten(1).to(w.device, w.dtype).T
    return kept / a.sum(dim=-1, keepdim=True).clamp_min(1e-12)


# ── N7: pieces (NOVELTY_N7_EXPLAINED.md) ──────────────────────────────────
# The patterns of one family never overlap and together cover the 3×3 kernel exactly
# (a Latin square), so any kernel is the sum of its family's three pieces.
FAMILIES = [(0, 4, 5),    # family A: P0 P4 P5
            (1, 2, 3)]    # family B: P1 P2 P3

# Block code (4 bits): bit 3 = family, bits 0-2 = which of the family's pieces are kept
# (bit c = piece FAMILIES[f][c]). Skip (no piece) and dense (all three) are always written
# with family 0, so codes 8 and 15 never occur.
PIECE_MASKS = torch.stack([route_mask(ROUTES[FAMILIES[f][c]]) for f in range(2) for c in range(3)]).view(2, 3, 3, 3)
BLOCK_MASKS = torch.stack([(PIECE_MASKS[code >> 3] * torch.tensor([(code >> c) & 1 for c in range(3)],
                                                                   dtype=torch.float32).view(3, 1, 1)).sum(0)
                           for code in range(16)])                  # [16,3,3]
BLOCK_CODE_BITS = 4


def block_pieces(code):
    """Pattern codes (P0-P5) of the pieces in a block code, in bit order: the order they run in."""
    f, bits = code >> 3, code & 7
    return [FAMILIES[f][c] for c in range(3) if (bits >> c) & 1]


def _piece_scores(w, block_size):
    """Per-family piece scores of each block, best first: (values, piece indices), both [Ob,Ci,2,3]."""
    Co, Ci = w.shape[:2]
    a = w.abs().view(Co // block_size, block_size, Ci, 9).sum(1)            # [Ob,Ci,9]
    s = a @ PIECE_MASKS.to(w.device, w.dtype).view(6, 9).T                  # [Ob,Ci,6]
    return s.view(*s.shape[:2], 2, 3).sort(dim=-1, descending=True)


def _lane_counts(gains, lanes, budget):
    """
    gains [Ob,Ci,3]: gain of each block's 1st, 2nd and 3rd piece (non-increasing; -1 = never).
    Every (output block, lane c % lanes) gets round(budget × channels in the lane) pieces, given to the
    largest gains. Returns pieces per block [Ob,Ci]. For a larger budget the chosen set only grows.
    """
    Ob, Ci = gains.shape[:2]
    pad = (-Ci) % lanes          # padded channels never win and do not count towards a budget
    g = torch.cat([gains, gains.new_full((Ob, pad, 3), -2.0)], 1) if pad else gains
    g = g.view(Ob, -1, lanes, 3).transpose(1, 2).reshape(Ob, lanes, -1)    # [Ob,lanes,(Ci/lanes)*3]
    n_ch = torch.tensor([len(range(ln, Ci, lanes)) for ln in range(lanes)], device=gains.device)
    K = torch.round(budget * n_ch.to(gains.dtype)).long()                  # pieces per lane
    rank = g.argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)     # stable: ties go to the lower channel
    take = (rank < K.view(1, lanes, 1)).view(Ob, lanes, -1, 3).sum(-1)     # [Ob,lanes,Ci/lanes]
    return take.transpose(1, 2).reshape(Ob, -1)[:, :Ci]


def _codes(f, order, k):
    """Block codes from family f [Ob,Ci], that family's piece order [Ob,Ci,3] and piece count k [Ob,Ci]."""
    bit = (2 ** order).cumsum(-1)                                           # bits of the top-j pieces
    bits = torch.cat([bit.new_zeros(*bit.shape[:-1], 1), bit], -1).gather(-1, k.unsqueeze(-1)).squeeze(-1)
    return torch.where((bits == 0) | (bits == 7), bits, f * 8 + bits)


def _check(Co, block_size, budgets, max_pieces):
    if Co % block_size or not all(0 < b <= max_pieces <= 3 for b in budgets):
        raise ValueError(f"Bad pieces settings: Co={Co}, block_size={block_size}, budget={budgets}, "
                         f"max_pieces={max_pieces}")


@torch.no_grad()
def select_pieces(w, block_size=4, lanes=4, budget=1.0, max_pieces=3):
    """
    Block codes [Co/G, Ci] for one 3×3 layer, by ℓ1.
      A block is G consecutive output channels × one input channel. Its pieces are scored by the ℓ1 they
      keep, summed over the G kernels. The input lane of channel ci is ci % lanes, and every
      (output block, lane) gets the same budget: round(budget × channels in the lane) pieces in total, so
      all lanes run the same number of passes. Within a lane the budget goes to the largest gains.
      For k pieces a block uses whichever family keeps the most, so the gain of each extra piece never
      increases, and taking the top gains is optimal.
    """
    _check(w.shape[0], block_size, [budget], max_pieces)
    sv, order = _piece_scores(w, block_size)
    pre = torch.cat([sv.new_zeros(*sv.shape[:-1], 1), sv.cumsum(-1)], -1)  # [Ob,Ci,2,4] kept by k pieces
    value, fam = pre.max(dim=2)                                             # [Ob,Ci,4]
    gains = value[..., 1:] - value[..., :-1]                                # [Ob,Ci,3]
    gains[..., max_pieces:] = -1.0                                          # never chosen (gains are >= 0)
    k = _lane_counts(gains, lanes, budget)
    f = fam.gather(-1, k.unsqueeze(-1)).squeeze(-1)                         # family used for k pieces
    Ob, Ci = k.shape
    return _codes(f, order.gather(2, f.view(Ob, Ci, 1, 1).expand(Ob, Ci, 1, 3)).squeeze(2), k)


@torch.no_grad()
def select_nested(w, block_size=4, lanes=4, budgets=(2 / 3, 1.0, 4 / 3), max_pieces=3):
    """
    N8: block codes for several budgets at once, [L,Co/G,Ci], nested: at a smaller budget every block keeps
    a prefix of the pieces it keeps at a larger one, so the hardware just stops each lane's job list earlier.
      1. Allocate at the largest budget as select_pieces does, and fix each block's family there (the best
         single piece's family for blocks with 0 or 3 pieces).
      2. Within the fixed family the pieces run best first. Every budget takes the largest of these gains
         per lane, so the chosen sets grow with the budget.
    """
    budgets = sorted(budgets)
    _check(w.shape[0], block_size, budgets, max_pieces)
    top = select_pieces(w, block_size, lanes, budgets[-1], max_pieces)
    sv, order = _piece_scores(w, block_size)
    n_top = top & 7
    best_single = sv[..., 0].argmax(-1)
    f = torch.where((n_top == 0) | (n_top == 7), best_single, top >> 3)    # [Ob,Ci]
    Ob, Ci = f.shape
    idx = f.view(Ob, Ci, 1, 1).expand(Ob, Ci, 1, 3)
    gains, order_f = sv.gather(2, idx).squeeze(2).clone(), order.gather(2, idx).squeeze(2)
    gains[..., max_pieces:] = -1.0
    return torch.stack([_codes(f, order_f, _lane_counts(gains, lanes, b)) for b in budgets])


def block_kernel_masks(code, block_size):
    """Block codes [Ob,Ci] -> kernel masks [Ob*G,Ci,3,3]."""
    return BLOCK_MASKS.to(code.device)[code].repeat_interleave(block_size, dim=0)
