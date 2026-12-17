"""Token-level pasting: frozen-model tokens of TMA tumour spliced into lymph node tiles' token grids.

research-notes/ideas/lymph-nodes-token-level-pasting.md (2026-12-17). Pixel pasting of TMA tumour cells into lymph node
tiles taught paste cues (colour cast, halo; the decoy diagnostics of 2026-11-18/19) and lowered coverage. The backbone is
frozen and only the head trains, so the head can instead be shown lymph node tiles whose feature map holds, at a few
token positions, the tokens of TMA tumour (all its layers alike), with the donor's targets there: feature-level copy-paste
(arXiv:2307.11477), hidden-block swap (arXiv:2006.07794) and token swapping in ViTs (arXiv:2503.02459), here across
tissues, on a frozen model, training only the head.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F


if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor


class TokenPasting:
    """Splices token blocks of the batch's TMA tiles into its negative lymph node tiles (training only).

    Per recipient — a tile of ``recipient_cohorts`` with tile label <= 0.5 (a tumour-free lymph node tile; the training
    has no other) — with probability ``p`` one to ``pastes[1]`` tumour blocks and, independently, with ``benign_p`` as
    many benign blocks: square blocks of ``sizes`` tokens a side (Virchow2: 14 px, ~6.8 um; 2 x 2 tokens ~ one tumour
    cell), each from a random donor tile of the batch and a random place in it, put at a random place of the recipient
    where every cell is in its ``paste_region`` (meta, TileSegmentationDataset: tissue within the node) and not taken by
    an earlier block. The targets and ignore of the block's cells come with it.

    - tumour block: from a tile with label > 0.5 (TMA tumour, control cores), a block whose cells' mean target is at
      least ``min_tumour`` and none of whose cells is ignored (>= 0.5).
    - benign block: from a tile outside ``recipient_cohorts`` (TMA, control cores), a block of tissue (paste_region)
      whose cells' targets are all 0 and none ignored — spliced with its targets (0), so that "a TMA token in a lymph
      node" is not itself a cue for tumour.

    Returns the features, targets and ignore grids with the blocks in, and which tiles got any (for HardNegativeMining,
    which then leaves them out of the bank). Draws from torch's generator (seeded by the trainer's seed).
    """

    def __init__(
        self,
        p: float = 0.5,
        benign_p: float = 0.5,
        pastes: Sequence[int] = (1, 3),
        sizes: Sequence[int] = (1, 2),
        min_tumour: float = 0.5,
        recipient_cohorts: Sequence[str] = ("mmci_ihc_2023",),
    ) -> None:
        self.p = p
        self.benign_p = benign_p
        self.pastes = (int(pastes[0]), int(pastes[1]))
        self.sizes = [int(s) for s in sizes]
        self.min_tumour = min_tumour
        self.recipient_cohorts = set(recipient_cohorts)
        self.last_stats: dict[str, float] = {}

    def __call__(
        self,
        features: Tensor,
        grids: Tensor,
        ignore: Tensor | None,
        meta: dict[str, Any],
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
        batch, _, tokens, _ = features.shape
        cells = (
            grids.shape[-1] // tokens
        )  # target cells per token side (2: grid 32, 16 tokens)
        assert cells * tokens == grids.shape[-1], (grids.shape, features.shape)
        spliced = torch.zeros(batch, dtype=torch.bool, device=features.device)
        if "paste_region" not in meta:
            raise ValueError(
                "token pasting needs meta paste_region (TileSegmentationDataset paste_region)"
            )
        labels = torch.as_tensor(meta["label"]).float().cpu().numpy()
        cohorts = np.asarray(meta["cohort"], dtype=object)
        from_lymph_node = np.isin(cohorts, list(self.recipient_cohorts))
        recipients = np.flatnonzero(from_lymph_node & (labels <= 0.5))
        tumour_donors = np.flatnonzero(labels > 0.5)
        benign_donors = np.flatnonzero(~from_lymph_node)
        if not len(recipients):
            self.last_stats = {}
            return features, grids, ignore, spliced

        grids = grids.clone()
        ignore = None if ignore is None else ignore.clone()
        known = torch.zeros_like(grids) if ignore is None else ignore.float()
        region = torch.as_tensor(meta["paste_region"]).to(grids.device).float()
        # Per token: the mean target, the largest target, the largest ignore, the smallest region of its cells.
        mean_t = F.avg_pool2d(grids.float()[:, None], cells)[:, 0]
        max_t = F.max_pool2d(grids.float()[:, None], cells)[:, 0]
        max_i = F.max_pool2d(known[:, None], cells)[:, 0]
        min_r = -F.max_pool2d(-region[:, None], cells)[:, 0]
        # Per block size: block statistics at every place (B, tokens - s + 1, tokens - s + 1), on the CPU once.
        maps = {}
        for s in self.sizes:
            tumour = (
                F.avg_pool2d(mean_t[:, None], s, stride=1)[:, 0] >= self.min_tumour
            ) & (F.max_pool2d(max_i[:, None], s, stride=1)[:, 0] < 0.5)
            benign = (
                (F.max_pool2d(max_t[:, None], s, stride=1)[:, 0] <= 0)
                & (F.max_pool2d(max_i[:, None], s, stride=1)[:, 0] < 0.5)
                & (-F.max_pool2d(-min_r[:, None], s, stride=1)[:, 0] >= 0.5)
            )
            free = -F.max_pool2d(-min_r[:, None], s, stride=1)[:, 0] >= 0.5
            maps[s] = {
                "tumour": tumour.cpu().numpy(),
                "benign": benign.cpu().numpy(),
                "region": free.cpu().numpy(),
            }
        # Per block size and kind: the donors with any such block, and their blocks' places (a donor first, then a place).
        sources = {
            (s, kind): [
                (d, *np.argwhere(maps[s][kind][d]).T)
                for d in donors.tolist()
                if maps[s][kind][d].any()
            ]
            for s in self.sizes
            for kind, donors in (("tumour", tumour_donors), ("benign", benign_donors))
        }

        draw = lambda high: int(torch.randint(high, (1,)).item())  # noqa: E731
        coin = lambda: float(torch.rand(1).item())  # noqa: E731
        counts = {"tumour": 0, "benign": 0, "no_room": 0, "no_donor": 0}
        occupied = np.zeros((batch, tokens, tokens), dtype=bool)
        for r in recipients.tolist():
            for kind, chance in (("tumour", self.p), ("benign", self.benign_p)):
                if chance <= 0 or coin() >= chance:
                    continue
                for _ in range(
                    self.pastes[0] + draw(self.pastes[1] - self.pastes[0] + 1)
                ):
                    s = self.sizes[draw(len(self.sizes))]
                    pool = sources[s, kind]
                    if not pool:
                        counts["no_donor"] += 1
                        continue
                    donor, ys, xs = pool[draw(len(pool))]
                    j = draw(len(ys))
                    sy, sx = int(ys[j]), int(xs[j])
                    # Free places of the recipient: in its region and clear of earlier blocks.
                    taken = np.lib.stride_tricks.sliding_window_view(
                        occupied[r], (s, s)
                    ).any(axis=(-1, -2))
                    places = np.argwhere(maps[s]["region"][r] & ~taken)
                    if not len(places):
                        counts["no_room"] += 1
                        continue
                    ty, tx = (int(v) for v in places[draw(len(places))])
                    features[r, :, ty : ty + s, tx : tx + s] = features[
                        donor, :, sy : sy + s, sx : sx + s
                    ]
                    a, b = (
                        slice(ty * cells, (ty + s) * cells),
                        slice(tx * cells, (tx + s) * cells),
                    )
                    c, d = (
                        slice(sy * cells, (sy + s) * cells),
                        slice(sx * cells, (sx + s) * cells),
                    )
                    grids[r, a, b] = grids[donor, c, d]
                    if ignore is not None:
                        ignore[r, a, b] = ignore[donor, c, d]
                    occupied[r, ty : ty + s, tx : tx + s] = True
                    spliced[r] = True
                    counts[kind] += 1
        self.last_stats = {
            **{k: float(v) for k, v in counts.items()},
            "recipients": float(len(recipients)),
            "spliced_tiles": float(spliced.sum().item()),
        }
        return features, grids, ignore, spliced
