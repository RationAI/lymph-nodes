from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import torch.nn.functional as F
from lightning.pytorch.trainer.states import TrainerFn
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryAUROC, BinaryF1Score

from lymph_nodes.meta_arch import MetaArch, _kept, _select


if TYPE_CHECKING:
    from lightning.pytorch.utilities.types import OptimizerLRScheduler
    from torch import Tensor

    from lymph_nodes.modeling.token_pasting import TokenPasting
    from lymph_nodes.typedefs import Batch, Input, Outputs


def tile_scores(
    probabilities: Tensor,
    meta: dict[str, Any] | None = None,
    mode: Literal["max", "mean"] = "max",
    region: Literal["full", "centre"] = "centre",
) -> Tensor:
    """Tile scores (B,) from per-patch probabilities (B, g, g).

    ``mode``: the most confident patch (``max``) or the predicted coverage (``mean``).
    ``region``: all patches (``full``), or, where tiles overlap, each tile's centre
    (``centre``): meta ``centre_clip`` (TileSegmentationDataset), the patches cut off
    each side — then every point of the slide is scored by the one tile in which it
    has the most context, not by up to four, from their edges too. The same for the
    tile, slide and lesion metrics (SegmentationMetaArch, SlideMetrics, LesionMetrics).
    """
    flat = probabilities.flatten(1)
    clip = meta.get("centre_clip") if meta is not None and region == "centre" else None
    if clip is None or not bool(torch.as_tensor(clip).any()):
        return flat.amax(dim=1) if mode == "max" else flat.mean(dim=1)
    g = probabilities.shape[-1]
    cut = torch.as_tensor(clip, device=flat.device).view(-1, 1)
    index = torch.arange(g, device=flat.device)
    inside = (index >= cut) & (index < g - cut)  # (B, g)
    centre = (inside[:, :, None] & inside[:, None, :]).flatten(1)
    if mode == "max":
        return torch.where(centre, flat, -torch.inf).amax(dim=1)
    return (flat * centre).sum(dim=1) / centre.sum(dim=1)


class SegmentationMetaArch(MetaArch):
    """Per-patch (segmentation) cancer classifier on the patch tokens of a frozen model.

    ``backbone`` maps tiles to a (B, C, g, g) feature map — FrozenFoundationModel, its
    patch tokens — and ``decode_head`` that to one logit per patch, (B, 1, g, g): e.g.
    a 1x1 convolution, a linear probe of every patch token; a head with ``uses_image``
    gets the tiles as well (UpsamplingHead). Trained per patch against
    the target grid (TileSegmentationDataset: each patch's coverage, a soft target)
    with ``criterion``: BCE when not given, e.g. DiceFocalLoss
    (configs/model/foundation_segmentation.yaml). A model whose patch grid differs from
    the targets' (GigaPath: 16 px patches, 14 x 14 per 224 px tile, against the
    16 x 16 grids of 14 px) has its logits bilinearly resized to the target grid first.

    Evaluated per patch (``<phase>/patch/{auroc,f1}``, a patch counting as cancer when
    its target is above 0.5) and per tile, like MetaArch — overall and per cohort, the
    same tile labels (meta["label"]) and PredictionMasks — with a tile scored by its
    patches' probabilities: ``tile_score="max"``, its most confident patch (detection:
    is there cancer in the tile?), or ``"mean"``, its predicted coverage. The validation
    and test steps return the per-patch logits (B, g, g), so the masks show patches.
    Samples flagged ``ignore`` are left out of the loss and the metrics, as in MetaArch.
    Patches whose label is unknown (meta ``ignore_grid``, TileSegmentationDataset's
    ``ignore_grids``) are weighted by the share known, 1 - ignore, in the loss (which
    must take ``weights``, as DiceFocalLoss) and left out of the patch metrics when
    mostly unknown. A criterion with ``components`` (DiceFocalLoss) has its terms logged
    apart too, ``<phase>/loss/<term>``; Dice only for batches with tumour (on a
    tumour-free one it measures the probabilities' sum, not an overlap).
    Samples with a second target grid, the pathologists' outlines when the targets are
    the refined labels (meta ``outline_grid``, TileSegmentationDataset's
    ``outline_grids``) get the patch metrics against it too, ``<phase>/patch/outline/``;
    and the patches of tiles not flagged ambiguous (meta ``ambiguous``, TileLabels) get
    them again as ``<phase>/patch/unambiguous/``. ``tile_region``: whether overlapping
    tiles are scored by their centre (see tile_scores).

    Training: AdamW at ``lr``, constant or (``lr_schedule="cosine"``) after
    ``warmup_steps`` of linear warm-up down a cosine to ``min_lr_ratio`` x ``lr`` at the
    last step (max_epochs). With ``ema_decay``, an exponential moving average of the
    head's weights (``ema_head``) is kept after every optimizer step and evaluates (validation,
    test, checkpoints' use): it smooths the epoch-to-epoch swings of the head itself.

    The frozen backbone is left out of checkpoints (it is reloaded from the hub); a
    backbone with trainable weights (FrozenFoundationModel's LoRA) has them trained with
    the head and kept in checkpoints.

    Two training options, off by default (2026-12-17):

    - ``component_weight_cap``: per-component loss weights (research-notes/ideas/
      lymph-nodes-component-balanced-tma.md; arXiv:2612.13994 Eq. 7, blob loss
      arXiv:2205.08209): each positive component of the batch's targets (meta
      ``component_cells``, TileSegmentationDataset ``component_sizes``) of at least
      ``component_min_cells`` cells weighs the same in total — a cell of a component
      of n cells gets (P / K) / n, P the batch's cells in such components and K their
      number, so the positives' total weight stays as without, moved from the tumour
      sheets to the small components — capped at ``component_weight_cap``. Other
      cells weigh 1. Training loss only; validation is unweighted.
    - ``token_pasting``: lymph_nodes.modeling.TokenPasting between the backbone and the
      head (training only; meta ``paste_region``), its splices' counts logged as
      ``train/token_pasting/<count>``; the tiles it splices into are flagged (meta
      ``spliced``) for HardNegativeMining, which leaves them out of its bank.
    """

    def __init__(
        self,
        backbone: nn.Module,
        decode_head: nn.Module,
        lr: float = 1e-4,
        weight_decay: float = 0.05,
        tile_score: Literal["max", "mean"] = "max",
        criterion: nn.Module | None = None,
        tile_region: Literal["full", "centre"] = "centre",
        lr_schedule: Literal["constant", "cosine"] = "constant",
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.0,
        ema_decay: float | None = None,
        component_weight_cap: float | None = None,
        component_min_cells: int = 4,
        token_pasting: TokenPasting | None = None,
    ) -> None:
        super().__init__(
            backbone,
            decode_head,
            lr=lr,
            weight_decay=weight_decay,
            criterion=criterion,
        )
        self.tile_score = tile_score
        self.tile_region = tile_region
        if component_weight_cap is not None and token_pasting is not None:
            # The component sizes come from the dataset, before any splice.
            raise ValueError("component weights and token pasting are not combined")
        self.component_weight_cap = component_weight_cap
        self.component_min_cells = component_min_cells
        self.token_pasting = token_pasting
        self.lr_schedule = lr_schedule
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        self.ema_head = (
            AveragedModel(decode_head, multi_avg_fn=get_ema_multi_avg_fn(ema_decay))
            if ema_decay
            else None
        )
        self._ema_step = 0  # the trainer's global_step at the last average update
        # With LoRA the average covers its weights too: the head alone, averaged over
        # features the trained backbone no longer gives, would be evaluated on the newest
        # ones. Kept as buffers (ema_lora.<name with __ for .>) and swapped into the
        # backbone for evaluation (on_*_model_eval); checkpoints keep both.
        self.ema_decay = ema_decay
        self.ema_lora: nn.Module | None = None
        self._lora_swapped = False
        lora = self._lora_parameters()
        if ema_decay and lora:
            self.ema_lora = nn.Module()
            for name, parameter in lora:
                self.ema_lora.register_buffer(
                    name.replace(".", "__"), parameter.detach().clone()
                )
        # Checkpoints hold the head only (on_save_checkpoint).
        self.strict_loading = False

        # Binned AUROC: exact AUROC would keep every patch of the epoch (256 per tile).
        patch_metrics = MetricCollection(
            {"auroc": BinaryAUROC(thresholds=200), "f1": BinaryF1Score()}
        )
        self.val_patch_metrics = _patch_metric_sets(patch_metrics, "validation")
        self.test_patch_metrics = _patch_metric_sets(patch_metrics, "test")

    def forward(self, x: Input) -> Outputs:
        return self._head(self.backbone(x), x)

    def _head(self, features: Tensor, x: Input) -> Outputs:
        # Training steps the head; its weight average, if kept, evaluates.
        head = (
            self.ema_head.module
            if self.ema_head is not None and not self.training
            else self.decode_head
        )
        if getattr(head, "uses_image", False):  # e.g. UpsamplingHead
            return head(features, x).squeeze(1)
        return head(features).squeeze(1)

    def configure_optimizers(self) -> OptimizerLRScheduler:  # type: ignore[override]
        # The head, and the backbone's trainable weights if it has any (LoRA:
        # FrozenFoundationModel.trainable_parameters), at the same learning rate.
        trainable = getattr(self.backbone, "trainable_parameters", None)
        groups: list[dict[str, Any]] = [{"params": list(self.decode_head.parameters())}]
        backbone = list(trainable()) if trainable is not None else []
        if backbone:
            groups.append({"params": backbone})
        optimizer = torch.optim.AdamW(
            groups, lr=self.lr, weight_decay=self.weight_decay
        )
        if self.lr_schedule == "constant":
            return optimizer
        total = max(int(self.trainer.estimated_stepping_batches), 1)
        warmup, floor = self.warmup_steps, self.min_lr_ratio

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = min((step - warmup) / max(total - warmup, 1), 1.0)
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, factor)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        # Once per optimizer step, right after it: with gradient accumulation the
        # weights change only every accumulate_grad_batches batches, and averaging the
        # same weights again would shorten the average's memory by that factor
        # (2026-11-24: the LoRA fits, 8 x 32, updated 8 times per step).
        step = self.trainer.global_step
        if self.ema_head is not None and step != self._ema_step:
            self._ema_step = step
            if self.ema_lora is not None:
                pairs = self._lora_pairs()
                with torch.no_grad():
                    if (
                        int(self.ema_head.n_averaged) == 0
                    ):  # as AveragedModel: copy first
                        for parameter, average in pairs:
                            average.copy_(parameter)
                    else:
                        torch._foreach_lerp_(
                            [average for _, average in pairs],
                            [parameter.detach() for parameter, _ in pairs],
                            1 - cast("float", self.ema_decay),
                        )
            self.ema_head.update_parameters(self.decode_head)

    def _lora_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """The backbone's LoRA weights by name (FrozenFoundationModel), none without."""
        return [
            (name, parameter)
            for name, parameter in self.backbone.named_parameters()
            if ".lora_" in f".{name}"
        ]

    def _lora_pairs(self) -> list[tuple[nn.Parameter, Tensor]]:
        """Each LoRA weight with its average (``ema_lora``)."""
        assert self.ema_lora is not None
        return [
            (parameter, getattr(self.ema_lora, name.replace(".", "__")))
            for name, parameter in self._lora_parameters()
        ]

    def _swap_lora(self, averaged: bool) -> None:
        """The LoRA weights' average into the backbone (``averaged``), or back out."""
        if self.ema_lora is None or self._lora_swapped == averaged:
            return
        with torch.no_grad():
            for parameter, average in self._lora_pairs():
                trained = parameter.detach().clone()
                parameter.copy_(average)
                average.copy_(trained)
        self._lora_swapped = averaged

    def on_validation_model_eval(self) -> None:
        super().on_validation_model_eval()
        self._swap_lora(True)

    def on_validation_model_train(self) -> None:
        self._swap_lora(False)
        super().on_validation_model_train()

    def on_test_model_eval(self) -> None:
        super().on_test_model_eval()
        self._swap_lora(True)

    def on_test_model_train(self) -> None:
        self._swap_lora(False)
        super().on_test_model_train()

    def on_predict_model_eval(self) -> None:
        super().on_predict_model_eval()
        self._swap_lora(True)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # The frozen backbone comes from the hub; only its trained LoRA weights stay.
        state = checkpoint["state_dict"]
        for key in [
            k for k in state if k.startswith("backbone.") and ".lora_" not in k
        ]:
            del state[key]
        # Saved during validation (ModelCheckpoint), the averages are in the backbone:
        # each name keeps its own values.
        if self._lora_swapped:
            for name, _ in self._lora_parameters():
                own, average = f"backbone.{name}", "ema_lora." + name.replace(".", "__")
                state[own], state[average] = state[average], state[own]

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # A checkpoint without a weight average (trained without one) evaluates with
        # its own weights: the head's, and LoRA's if it has any.
        state = checkpoint["state_dict"]
        if self.ema_lora is not None and not any(
            k.startswith("ema_lora.") for k in state
        ):
            for name, _ in self._lora_parameters():
                if f"backbone.{name}" in state:
                    state["ema_lora." + name.replace(".", "__")] = state[
                        f"backbone.{name}"
                    ]
        if self.ema_head is None or any(k.startswith("ema_head.") for k in state):
            return
        for key in [k for k in state if k.startswith("decode_head.")]:
            state["ema_head.module." + key.removeprefix("decode_head.")] = state[key]
        state["ema_head.n_averaged"] = torch.tensor(1, dtype=torch.long)

    def training_step(self, batch: Batch, batch_idx: int) -> dict[str, Tensor]:  # type: ignore[override]
        tiles, grids, meta = batch
        ignore = meta.get("ignore_grid")
        if self.token_pasting is not None:
            features, grids, ignore, spliced = self.token_pasting(
                self.backbone(tiles), grids, ignore, meta
            )
            meta["spliced"] = spliced  # for HardNegativeMining
            logits = self._resized(self._head(features, tiles), grids)
            for name, value in self.token_pasting.last_stats.items():
                self.log(f"train/token_pasting/{name}", value, on_epoch=True)
        else:
            logits = self._logits(tiles, grids)
        extra = None
        if self.component_weight_cap is not None:
            if "component_cells" not in meta:
                raise ValueError(
                    "component weights need meta component_cells "
                    "(TileSegmentationDataset component_sizes)"
                )
            extra = component_weights(
                meta["component_cells"].to(grids.device),
                self.component_min_cells,
                self.component_weight_cap,
            )
        loss = self._loss(logits, grids, ignore, extra)
        self.log("train/loss", loss, on_step=True, prog_bar=True)
        self._log_terms("train", logits.detach(), grids, ignore, on_step=True)
        # The logits too, for callbacks on the step's predictions (HardNegativeMining).
        return {"loss": loss, "logits": logits.detach()}

    def _log_terms(
        self,
        phase: str,
        logits: Tensor,
        grids: Tensor,
        ignore: Tensor | None,
        **log_kwargs: Any,
    ) -> None:
        """The criterion's terms apart, if it has ``components`` (see the class)."""
        components = getattr(self.criterion, "components", None)
        if components is None:
            return
        weights = None if ignore is None else 1 - ignore.to(grids.device).float()
        with torch.no_grad():
            terms = components(logits, grids.float(), weights)
            known = grids.float() if weights is None else grids.float() * weights
            has_tumour = bool(known.sum() > 0)
        for name, value in terms.items():
            if name != "dice" or has_tumour:
                self.log(f"{phase}/loss/{name}", value, **log_kwargs)

    def _loss(
        self,
        logits: Tensor,
        grids: Tensor,
        ignore: Tensor | None,
        extra: Tensor | None = None,
    ) -> Tensor:
        """The criterion, the patches weighted by the share of them with a known label.

        ``extra`` (the per-component weights) goes to the criterion as its ``scale``
        (DiceFocalLoss): linear in every term, apart from the known-label weights, which
        are in [0, 1] — weights above 1 among them would enter Dice's overlap squared.
        """
        kwargs = {} if extra is None else {"scale": extra}
        if ignore is None:
            return self.criterion(logits, grids.float(), **kwargs)
        weights = 1 - ignore.to(grids.device).float()
        return self.criterion(logits, grids.float(), weights=weights, **kwargs)

    def validation_step(self, batch: Batch, batch_idx: int) -> Outputs:
        logits, keep = self._evaluate(batch, "validation", self.val_patch_metrics)
        if keep is not None:
            scores = self._tile_scores(logits[keep], _select(batch[2], keep))
            labels = batch[2]["label"][keep] > 0.5
            self.val_metrics.update(scores, labels)
            self.log_dict(self.val_metrics, on_epoch=True)
            if self.trainer.state.fn == TrainerFn.VALIDATING:
                self._collect_by_cohort(scores, labels, _select(batch[2], keep))
        return logits

    def test_step(self, batch: Batch, batch_idx: int) -> Outputs:
        logits, keep = self._evaluate(batch, "test", self.test_patch_metrics)
        if keep is not None:
            scores = self._tile_scores(logits[keep], _select(batch[2], keep))
            labels = batch[2]["label"][keep] > 0.5
            self.test_metrics.update(scores, labels)
            self.log_dict(self.test_metrics, on_epoch=True)
            self._collect_by_cohort(scores, labels, _select(batch[2], keep))
        return logits

    def _logits(self, tiles: Tensor, grids: Tensor) -> Tensor:
        """Per-patch logits on the grid of the targets (B, g, g)."""
        return self._resized(self(tiles), grids)

    @staticmethod
    def _resized(logits: Tensor, grids: Tensor) -> Tensor:
        """Logits bilinearly resized to the targets' grid where it differs."""
        if logits.shape[-2:] != grids.shape[-2:]:
            logits = F.interpolate(
                logits.unsqueeze(1), size=grids.shape[-2:], mode="bilinear"
            ).squeeze(1)
        return logits

    def _evaluate(
        self,
        batch: Batch,
        phase: str,
        patch_metrics: nn.ModuleDict,
    ) -> tuple[Tensor, Tensor | None]:
        """Per-patch logits of all tiles and the mask of the counted ones; logs the patch side."""
        tiles, grids, meta = batch
        logits = self._logits(tiles, grids)
        keep = _kept(meta, logits)
        if keep is None:
            return logits, None
        ignore = meta.get("ignore_grid")
        if ignore is not None:
            ignore = ignore.to(grids.device)[keep.to(grids.device)]
        self.log(
            f"{phase}/loss",
            self._loss(logits[keep], grids[keep], ignore),
            on_epoch=True,
            prog_bar=True,
            batch_size=int(keep.sum()),
        )
        self._log_terms(
            phase,
            logits[keep],
            grids[keep],
            ignore,
            on_epoch=True,
            batch_size=int(keep.sum()),
        )

        probabilities = torch.sigmoid(logits[keep].float())
        targets = grids[keep] > 0.5
        sets = [("all", probabilities, targets)]
        if "outline_grid" in meta:
            outline = meta["outline_grid"][keep.to(meta["outline_grid"].device)]
            sets.append(("outline", probabilities, outline.to(targets.device) > 0.5))
        clear = ~torch.as_tensor(meta["ambiguous"], dtype=torch.bool)[keep.cpu()]
        if clear.any():
            clear = clear.to(targets.device)
            sets.append(("unambiguous", probabilities[clear], targets[clear]))
        # Patches mostly of unknown label count in no patch metric.
        known = None if ignore is None else ignore < 0.5
        for name, preds, target in sets:
            metrics = cast("MetricCollection", patch_metrics[name])
            if known is None:
                metrics.update(preds.flatten(), target.flatten())
            else:
                mask = known[clear] if name == "unambiguous" else known
                if mask.any():
                    metrics.update(preds[mask], target[mask])
            self.log_dict(metrics, on_epoch=True)
        return logits, keep

    def _tile_scores(self, logits: Tensor, meta: dict[str, Any]) -> Tensor:
        """Tile probabilities from per-patch logits (B, g, g) (see tile_scores)."""
        return tile_scores(
            torch.sigmoid(logits.float()), meta, self.tile_score, self.tile_region
        )


def component_weights(sizes: Tensor, min_cells: int, cap: float) -> Tensor:
    """Per-cell loss weights that give each positive component of the batch the same total (see the class).

    ``sizes`` (B, g, g): the size (cells) of each cell's positive component, 0 outside
    (meta ``component_cells``). Components of at least ``min_cells`` cells: a cell of a
    component of n cells weighs (P / K) / n, at most ``cap``; every other cell 1.
    """
    sizes = sizes.float()
    counted = sizes >= max(min_cells, 1)
    if not bool(counted.any()):
        return torch.ones_like(sizes)
    total = counted.sum()  # P: cells in counted components
    components = (1 / sizes[counted]).sum()  # K: each component's cells sum to 1
    weights = ((total / components) / sizes.clamp_min(1)).clamp(max=cap)
    return torch.where(counted, weights, torch.ones_like(sizes))


def _patch_metric_sets(metrics: MetricCollection, phase: str) -> nn.ModuleDict:
    """The patch metrics of a phase: against the targets, the outlines, and unambiguous."""
    return nn.ModuleDict(
        {
            "all": metrics.clone(prefix=f"{phase}/patch/"),
            "outline": metrics.clone(prefix=f"{phase}/patch/outline/"),
            "unambiguous": metrics.clone(prefix=f"{phase}/patch/unambiguous/"),
        }
    )
