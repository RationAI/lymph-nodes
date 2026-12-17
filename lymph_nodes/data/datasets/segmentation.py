from __future__ import annotations

import copy
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from lymph_nodes.data.augmentations import DAB, cells_to_pixels, rgb_to_hed, tissue_mask
from lymph_nodes.data.components import component_cells, pixels_to_cells
from lymph_nodes.data.datasets.embedding import (
    CANCER_CODES,
    HEALTHY,
    HEALTHY_BROWNISH,
    HEALTHY_EXTERNAL,
    EmbeddingClassificationDataset,
)
from lymph_nodes.data.datasets.meta_dataset import column_values
from preprocessing.white_balance import WHITE_POINT_COLUMNS, apply_white_point


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ratiopath.openslide import OpenSlide

    from lymph_nodes.data.augmentations import CellPasting, TileAugmentation
    from lymph_nodes.data.datasets.embedding import TileLabels
    from lymph_nodes.data.datasets.meta_dataset import FilterCondition
    from lymph_nodes.typedefs import SegmentationSample


class TileSegmentationDataset(EmbeddingClassificationDataset):
    """Tile images with per-patch targets, for SegmentationMetaArch.

    The tiles, labels, filters and per-slide structure of EmbeddingClassificationDataset
    — so StratifiedEpochSampler, the per-cohort metrics and PredictionMasks work alike —
    from a tiling run with coverage grids (configs/experiment/tiling/*_segmentation.yaml).
    A sample is instead:

    - the tile's RGB pixels, read from its slide: uint8 (H, W, 3),
    - its target grid: float32 (grid, grid), the coverage of each patch — per tile the
      maximum over the ``target_grids`` columns it has (OverlayGrid output; e.g.
      ``cytokeratin_grid`` for TMAs, ``annotation_grid`` for lymph nodes), 0 where it
      has none of them (e.g. a lymph node slide without an annotation mask, i.e. a
      negative one),
    - the usual meta, plus ``label``: the tile's TileLabels target, for tile metrics;
      with ``outline_grids`` (and ``outline_labels``, see EmbeddingClassificationDataset)
      also ``outline_grid``, a second target grid for a second set of patch metrics
      (SegmentationMetaArch), left out when the tiles have none of its columns; with
      ``ignore_grids`` also ``ignore_grid``, float32 (grid, grid), the share of each
      patch whose label is unknown (e.g. ``label_ignore_grid``: the ignore label of the
      TMA ground truth, preprocessing/tma_masks.py), which SegmentationMetaArch leaves
      out of the loss and the patch metrics; 0 for tiles without one;
    - and ``centre_clip``: the grid cells to cut off each side of the tile to keep its
      centre, where the slide's tiles overlap by a whole number of cells on each side
      (stride 112 of 224 px: 8 of 32), else 0 — for the tile scores
      (segmentation_meta_arch.tile_scores);
    - ``index``: the sample's position in the dataset, and with ``vivid_dab`` ``vivid``:
      whether the tile, as read (before pasting and augmentation), holds a vivid
      DAB-stained spot — at least ``vivid_pixels`` pixels of DAB density above
      ``vivid_dab`` — for HardNegativeBank, which never banks such a tile (a negative
      slide's missed isolated tumour cell).

    ``grid`` is the side of the target grids (OverlayGrid's ``grid`` in the tiling),
    so that a batch none of whose tiles has a grid still gets targets of that shape.

    Each DataLoader worker keeps at most ``max_open_slides`` slides open (least
    recently used closed first), all sharing one tile cache of ``cache_mib`` MiB:
    sampling across hundreds of lymph node slides, a handle per slide each with its own
    cache grew past the job's memory.

    For training (lymph_nodes.data.augmentations): ``cell_pasting`` pastes tumour cells
    cut from the cancer tiles of its ``donor_cohorts`` (TMAs) into the negative tiles of
    the other cohorts (lymph nodes; the healthy, healthy_brownish and healthy_external
    partitions), and the brown spots of other healthy_brownish tiles as negatives;
    ``augmentation`` then changes every tile's orientation, stain and focus, its target
    grid alike. Each worker draws from its own generator.

    Two options for training, off by default (2026-12-17, research-notes/ideas/
    lymph-nodes-component-balanced-tma.md and lymph-nodes-token-level-pasting.md):

    - ``component_sizes``: meta ``component_cells``, float32 (grid, grid), per cell the
      size (cells) of the positive component of the final target grid it belongs to, 0
      outside, and 0 for a component of at most ``component_small_cells`` cells touching
      the ignore label (lymph_nodes.data.components.component_cells) — for
      SegmentationMetaArch's per-component loss weights.
    - ``paste_region``: meta ``paste_region``, uint8 (grid, grid), 1 where tokens may be
      spliced into the tile (SegmentationMetaArch's ``token_pasting``): its tissue cells
      (the tissue grid, or the pixels' tissue_mask without one), within the lymph node
      where the tile has a node grid. Turned with the tile by the augmentation.
    """

    def __init__(
        self,
        uris: Iterable[str],
        target_grids: Sequence[str],
        grid: int = 16,
        max_open_slides: int = 64,
        cache_mib: int = 256,
        labels: TileLabels | None = None,
        tile_filters: Sequence[FilterCondition] = (),
        slide_filters: Sequence[FilterCondition] = (),
        exclude_unannotated_positive_slides: bool = False,
        ignore_unannotated_positive_slides: bool = False,
        outline_labels: TileLabels | None = None,
        outline_grids: Sequence[str] = (),
        ignore_grids: Sequence[str] = (),
        vivid_dab: float | None = None,
        vivid_pixels: int = 100,
        augmentation: TileAugmentation | None = None,
        cell_pasting: CellPasting | None = None,
        component_sizes: bool = False,
        component_small_cells: int = 39,
        paste_region: bool = False,
    ) -> None:
        self.augmentation = augmentation
        self.component_sizes = component_sizes
        self.component_small_cells = component_small_cells
        self.paste_region = paste_region
        self.cell_pasting = cell_pasting
        self._generator: np.random.Generator | None = None
        self.target_grids = list(target_grids)
        self.outline_grids = list(outline_grids)
        self.ignore_grids = list(ignore_grids)
        self.vivid_dab = vivid_dab
        self.vivid_pixels = vivid_pixels
        self.grid = grid
        self.max_open_slides = max_open_slides
        self.cache_mib = cache_mib
        self._open_slides: OrderedDict[int, OpenSlide] = OrderedDict()
        self._slide_cache: Any = None
        super().__init__(
            uris,
            labels=labels,
            tile_filters=tile_filters,
            slide_filters=slide_filters,
            exclude_unannotated_positive_slides=exclude_unannotated_positive_slides,
            ignore_unannotated_positive_slides=ignore_unannotated_positive_slides,
            outline_labels=outline_labels,
        )
        if self.outline_grids and not any(
            g in self.tiles.column_names for g in self.outline_grids
        ):
            print(f"outline_grids left out: none of {self.outline_grids} in the tiles")
            self.outline_grids = []
        if self.ignore_grids and not any(
            g in self.tiles.column_names for g in self.ignore_grids
        ):
            print(f"ignore_grids left out: none of {self.ignore_grids} in the tiles")
            self.ignore_grids = []
        # Per position in .slides (= in .datasets): where and how to read its tiles.
        self._slide_paths = [str(path) for path in column_values(self.slides, "path")]
        self._slide_levels = column_values(self.slides, "level").astype(int)
        self._tile_extents = np.stack(
            [
                column_values(self.slides, "tile_extent_x"),
                column_values(self.slides, "tile_extent_y"),
            ],
            axis=1,
        ).astype(int)
        # Grid cells to cut off each side of a tile for its centre (meta centre_clip).
        overlap = (
            self._tile_extents[:, 0]
            - column_values(self.slides, "stride_x").astype(int)
        ) * self.grid
        whole = (overlap > 0) & (overlap % (2 * self._tile_extents[:, 0]) == 0)
        self._centre_clip = np.where(
            whole, overlap // (2 * self._tile_extents[:, 0]), 0
        ).astype(int)
        # The slides' white points, if the slides table has them: tiles of underexposed
        # scans are corrected as in the tiling (preprocessing.white_balance).
        self._white_points = (
            np.stack(
                [
                    column_values(self.slides, c).astype(float)
                    for c in WHITE_POINT_COLUMNS
                ],
                axis=1,
            )
            if all(c in self.slides.column_names for c in WHITE_POINT_COLUMNS)
            else None
        )
        self._mpp = (
            column_values(self.slides, "mpp_x").astype(float)
            if "mpp_x" in self.slides.column_names
            else np.full(len(self._slide_paths), 0.5)
        )
        if cell_pasting is not None:
            self._pasting_pools(cell_pasting)

    def _pasting_pools(self, cell_pasting: CellPasting) -> None:
        """Positions (global indices) of the donors, recipients and brown donors."""
        (
            self._donors,
            self._recipients,
            self._brown_donors,
            self._paste_in_node,
        ) = self._pools(cell_pasting)
        self._donor_p = self._donor_probabilities(cell_pasting, self._donors)
        print(
            f"cell pasting: {len(self._donors)} donor tiles, "
            f"{int(self._recipients.sum())} recipients, "
            f"{len(self._brown_donors)} brown donors"
        )
        if len(self._donors) == 0:
            print("cell pasting left out: no donor tiles")
            self.cell_pasting = None

    def _pools(
        self, cell_pasting: CellPasting
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Donor positions, the recipient mask, brown donor positions, placement in the node."""
        index = self._get_batch_index()
        partitions = np.concatenate(
            [dataset.partition_labels() for dataset in self.datasets]  # type: ignore[attr-defined]
        )
        donor_cohort = np.isin(np.asarray(index.cohorts), cell_pasting.donor_cohorts)[
            index.slide_of
        ]
        # Not the mined hard negatives: they stay as they are, the confusers on their own.
        # Lymph node tiles only: TMA tiles are never in these partitions.
        negative = np.isin(partitions, [HEALTHY, HEALTHY_BROWNISH, HEALTHY_EXTERNAL])
        # Tumour cells from the donor cohorts' tumour tiles; unstained decoy cells from
        # any of their tiles, or the pool asked for.
        pool = cell_pasting.donor_pool
        if pool == "default":
            pool = "all" if cell_pasting.cut == "unstained" else "cancer"
        if pool == "cancer":
            donors = np.flatnonzero(donor_cohort & np.isin(partitions, CANCER_CODES))
        elif pool == "no_cytokeratin":
            coverage = self.tiles.data.column("cytokeratin_coverage").to_numpy(
                zero_copy_only=False
            )
            none = np.nan_to_num(coverage[index.rows].astype(float), nan=1.0) == 0
            donors = np.flatnonzero(donor_cohort & none)
        else:
            donors = np.flatnonzero(donor_cohort)
        recipients = negative
        brown_donors = np.flatnonzero(~donor_cohort & (partitions == HEALTHY_BROWNISH))
        # Within the lymph node: recipients with node coverage, placement on node_grid.
        columns = self.tiles.column_names
        in_node = bool(cell_pasting.within_node and "node_grid" in columns)
        if cell_pasting.within_node and "node_coverage" in columns:
            node = self.tiles.data.column("node_coverage").to_numpy(
                zero_copy_only=False
            )
            recipients &= np.nan_to_num(node[index.rows].astype(float)) > 0
        elif cell_pasting.within_node:
            print("cell pasting on all tissue: the tiles have no node_coverage")
        return donors, recipients, brown_donors, in_node

    def _donor_probabilities(
        self, cell_pasting: CellPasting, donors: np.ndarray
    ) -> np.ndarray | None:
        """Each donor's chance by ``cell_pasting.donor_weights`` (None: all alike).

        A group is the donors whose slide name starts with its key (the first key
        matching), its share of the draws its weight's; donors of no group are never
        drawn.
        """
        weights = cell_pasting.donor_weights
        if not weights or not len(donors):
            return None
        index = self._get_batch_index()
        names = np.asarray(index.names, dtype=str)[index.slide_of[donors]]
        probabilities = np.zeros(len(donors))
        claimed = np.zeros(len(donors), dtype=bool)
        sizes = {}
        for prefix, weight in weights.items():
            members = ~claimed & np.char.startswith(names, prefix)
            claimed |= members
            sizes[prefix] = int(members.sum())
            if members.any():
                probabilities[members] = float(weight) / members.sum()
        print(
            f"cell pasting donors by group: {sizes}; "
            f"{int((~claimed).sum())} in none, never drawn"
        )
        if probabilities.sum() <= 0:
            raise ValueError(f"donor_weights {weights}: no donor tile in any group")
        return probabilities / probabilities.sum()

    def _draw_donor(self, rng: np.random.Generator) -> int:
        """A donor position: by donor_weights' groups, or every donor alike."""
        if self._donor_p is None:
            return int(rng.choice(self._donors))
        return int(rng.choice(self._donors, p=self._donor_p))

    def __getstate__(self) -> dict[str, Any]:
        # Open slide handles stay in the process that opened them (DataLoader workers
        # open their own).
        return {
            **self.__dict__,
            "_open_slides": OrderedDict(),
            "_slide_cache": None,
            "_generator": None,
        }

    def _rng(self) -> np.random.Generator:
        """The worker's generator, seeded by its torch seed (distinct per worker)."""
        if self._generator is None:
            import torch

            info = torch.utils.data.get_worker_info()
            seed = info.seed if info is not None else torch.initial_seed()
            self._generator = np.random.default_rng(seed % 2**32)
        return self._generator

    def __getitems__(self, indices: Sequence[int]) -> list[SegmentationSample]:  # type: ignore[override]
        index = self._get_batch_index()
        batch = np.asarray(indices)
        grids = self._grids(index.rows[batch])
        outline = (
            self._grids(index.rows[batch], self.outline_grids)
            if self.outline_grids
            else None
        )
        ignores = (
            self._grids(index.rows[batch], self.ignore_grids)
            if self.ignore_grids
            else None
        )
        # The tiling's lymph node (per patch), where cells are pasted within it.
        node = (
            self._take_grid("node_grid", index.rows[batch])
            if self.cell_pasting is not None and self._paste_in_node
            else None
        )
        # The tiling's tissue (per patch), where the augmentations need it.
        tissue = (
            self._take_grid("tissue_grid", index.rows[batch])
            if (self.augmentation or self.cell_pasting or self.paste_region)
            and "tissue_grid" in self.tiles.column_names
            else None
        )
        # Where tokens may be spliced: within the node where the tile has a node grid.
        region_node = (
            self._take_grid("node_grid", index.rows[batch])
            if self.paste_region and "node_grid" in self.tiles.column_names
            else None
        )
        samples: list[SegmentationSample] = []
        for i, position in enumerate(batch.tolist()):
            slide = int(index.slide_of[position])
            tile_x, tile_y = int(index.tile_x[position]), int(index.tile_y[position])
            meta = {
                "name": index.names[slide],
                "cohort": index.cohorts[slide],
                "slide": slide,
                "tile_x": tile_x,
                "tile_y": tile_y,
                "ambiguous": bool(index.ambiguous[position]),
                "ignore": index.ignores[slide],
                "label": float(index.target[position]),
                "centre_clip": int(self._centre_clip[slide]),
                "index": int(position),
            }
            if outline is not None:
                meta["outline_grid"] = outline[i]
            if index.outline is not None:
                meta["outline_label"] = float(index.outline[position])
            tile, grid = self._read_tile(slide, tile_x, tile_y), grids[i]
            ignore = None if ignores is None else ignores[i]
            if self.vivid_dab is not None:
                dab = rgb_to_hed(tile)[..., DAB]
                meta["vivid"] = bool((dab > self.vivid_dab).sum() >= self.vivid_pixels)
            pixels = None
            if tissue is not None and tissue[1][i]:
                pixels = self._cell_pixels(tissue[0][i], tile.shape[0])
            if self.cell_pasting is not None and self._recipients[position]:
                where, inside = pixels, None
                if node is not None:  # within the node only (none if no node grid)
                    inside = (
                        self._cell_pixels(node[0][i], tile.shape[0])
                        if node[1][i]
                        else np.zeros(tile.shape[:2], dtype=bool)
                    )
                    where = inside if where is None else where & inside
                tile, grid = self._paste(tile, grid, slide, where, inside)
                if grid.max() > 0:  # cells pasted
                    meta["label"] = 1.0
            region = None
            if self.paste_region:
                region = self._paste_region(
                    tile,
                    None if tissue is None or not tissue[1][i] else tissue[0][i],
                    None
                    if region_node is None or not region_node[1][i]
                    else region_node[0][i],
                )
            if self.augmentation is not None:
                # The region turns with the tile: stacked behind the ignore grid, which
                # the augmentation only turns and flips (along its first two axes).
                stacked = ignore
                if region is not None:
                    base = np.zeros_like(grid) if ignore is None else ignore
                    stacked = np.stack([base, region], axis=-1)
                tile, grid, stacked = self.augmentation(
                    tile, grid, self._rng(), pixels, stacked
                )
                if region is not None:
                    assert stacked is not None
                    region = stacked[..., 1]
                    stacked = None if ignore is None else stacked[..., 0]
                ignore = stacked
            if ignore is not None:
                meta["ignore_grid"] = np.ascontiguousarray(ignore)
            if region is not None:
                meta["paste_region"] = (region >= 0.5).astype(np.uint8)
            if self.component_sizes:
                meta["component_cells"] = component_cells(
                    grid, ignore, self.component_small_cells
                )
            samples.append((tile, grid, meta))
        return samples

    def _paste_region(
        self, tile: np.ndarray, tissue: np.ndarray | None, node: np.ndarray | None
    ) -> np.ndarray:
        """Cells where tokens may be spliced: float32 (grid, grid), 1 or 0 (see the class)."""
        if tissue is not None:
            region = tissue.reshape(self.grid, self.grid) >= 128
        else:
            region = pixels_to_cells(tissue_mask(tile), self.grid) >= 0.5
        if node is not None:
            region &= node.reshape(self.grid, self.grid) >= 128
        return region.astype(np.float32)

    def _cell_pixels(self, cells: np.ndarray, size: int) -> np.ndarray:
        """A grid column's cells (>= half covered) as a (size, size) pixel mask."""
        covered = cells.reshape(self.grid, self.grid) >= 128
        return cells_to_pixels(covered, (size, size))

    def _paste(
        self,
        tile: np.ndarray,
        grid: np.ndarray,
        slide: int,
        tissue: np.ndarray | None,
        node: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``cell_pasting`` on a recipient tile, reading the donor tiles it needs.

        One donor tile, or with ``cell_pasting.pastes`` other than (1, 1) one per paste.
        """
        assert self.cell_pasting is not None
        rng = self._rng()
        donor: np.ndarray | list[np.ndarray] | None = None
        brown = None
        if rng.random() < self.cell_pasting.p:
            donor = self._read_donors(self.cell_pasting, rng)
        if len(self._brown_donors) and rng.random() < self.cell_pasting.negative_p:
            brown = self._read_position(int(rng.choice(self._brown_donors)))
        if donor is None and brown is None:
            return tile, grid
        return self.cell_pasting(
            tile,
            grid,
            float(self._mpp[slide]),
            rng,
            donor=donor,
            brown=brown,
            tissue=tissue,
            node=node,
        )

    def _read_donors(
        self, cell_pasting: CellPasting, rng: np.random.Generator
    ) -> np.ndarray | list[np.ndarray]:
        """The donor tile, or one per paste (as many as ``cell_pasting.pastes`` draws)."""
        low, high = cell_pasting.pastes
        if (low, high) == (1, 1):  # the random stream of the scenarios before pastes
            return self._read_position(self._draw_donor(rng))
        count = int(rng.integers(low, high + 1))
        return [self._read_position(self._draw_donor(rng)) for _ in range(count)]

    def synthetic_lesions(
        self,
        cell_pasting: CellPasting,
        count: int,
        seed: int = 0,
        keep_originals: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """``count`` tiles with pasted cells, the same ones for a ``seed``.

        Returns the tiles (n, H, W, 3) uint8, their grids (n, g, g) — what was pasted,
        per patch, marked whatever ``cell_pasting.mark`` says (decoys too) — and, with
        ``keep_originals``, the tiles as they were before the pasting (else None): for a
        measure of detection without positive lymph nodes
        (callbacks.SyntheticLesionMetrics). ``cell_pasting`` pastes into every tile (its
        ``p`` and the brown spots aside) this dataset's donor tiles into its recipient
        tiles — in the validation during fit, the held-out fold's TMA tumour tiles into
        its negative lymph node tiles, within the node as ``cell_pasting.within_node``
        says. No augmentation. Read in this process, by a copy of the dataset whose
        slides are closed after (the DataLoader workers keep their own).
        """
        donors, recipients, _, in_node = self._pools(cell_pasting)
        if not len(donors) or not recipients.any():
            raise ValueError(
                f"synthetic lesions: {len(donors)} donor tiles, "
                f"{int(recipients.sum())} recipient tiles"
            )
        donor_p = self._donor_probabilities(cell_pasting, donors)
        if not cell_pasting.mark:  # the grids say where the pastes are
            cell_pasting = copy.copy(cell_pasting)
            cell_pasting.mark = True
        reader = object.__new__(type(self))
        reader.__dict__.update(self.__getstate__())
        rng = np.random.default_rng(seed)
        index = self._get_batch_index()
        columns = self.tiles.column_names
        tiles: list[np.ndarray] = []
        grids: list[np.ndarray] = []
        originals: list[np.ndarray] = []
        try:
            for position in rng.permutation(np.flatnonzero(recipients)):
                if len(tiles) >= count:
                    break
                slide = int(index.slide_of[position])
                rows = index.rows[[position]]
                tile = original = reader._read_position(int(position))
                where = inside = None
                if "tissue_grid" in columns:
                    tissue = self._take_grid("tissue_grid", rows)
                    if tissue[1][0]:
                        where = self._cell_pixels(tissue[0][0], tile.shape[0])
                if in_node:
                    node = self._take_grid("node_grid", rows)
                    inside = (
                        self._cell_pixels(node[0][0], tile.shape[0])
                        if node[1][0]
                        else np.zeros(tile.shape[:2], dtype=bool)
                    )
                    where = inside if where is None else where & inside
                low, high = cell_pasting.pastes
                pastes = int(rng.integers(low, high + 1))
                donor = [
                    reader._read_position(
                        int(rng.choice(donors, p=donor_p))
                        if donor_p is not None
                        else int(rng.choice(donors))
                    )
                    for _ in range(pastes)
                ]
                tile, grid = cell_pasting(
                    tile,
                    np.zeros((self.grid, self.grid), dtype=np.float32),
                    float(self._mpp[slide]),
                    rng,
                    donor=donor,
                    tissue=where,
                    node=inside,
                )
                if grid.max() > 0:  # something pasted
                    tiles.append(tile)
                    grids.append(grid)
                    if keep_originals:
                        originals.append(original)
        finally:
            for handle in reader._open_slides.values():
                handle.close()
        if len(tiles) < count:
            print(f"synthetic lesions: {len(tiles)} of {count} (recipients ran out)")
        return (
            np.stack(tiles),
            np.stack(grids),
            np.stack(originals) if keep_originals else None,
        )

    def _read_position(self, position: int) -> np.ndarray:
        """The tile at a global index."""
        index = self._get_batch_index()
        return self._read_tile(
            int(index.slide_of[position]),
            int(index.tile_x[position]),
            int(index.tile_y[position]),
        )

    def _read_tile(self, slide: int, tile_x: int, tile_y: int) -> np.ndarray:
        from ratiopath.openslide import OpenSlide

        if slide in self._open_slides:
            self._open_slides.move_to_end(slide)
        else:
            if len(self._open_slides) >= self.max_open_slides:
                self._open_slides.popitem(last=False)[1].close()
            handle = OpenSlide(self._slide_paths[slide])
            self._share_cache(handle)
            self._open_slides[slide] = handle
        extent_x, extent_y = self._tile_extents[slide]
        tile = self._open_slides[slide].read_tile(
            tile_x, tile_y, extent_x, extent_y, self._slide_levels[slide]
        )
        white = None if self._white_points is None else self._white_points[slide]
        return apply_white_point(
            tile, white if white is not None and np.isfinite(white).all() else None
        )

    def _share_cache(self, handle: OpenSlide) -> None:
        """Points the handle at the worker's shared tile cache (OpenSlide >= 4.0 only)."""
        from openslide import OpenSlideCache, OpenSlideVersionError

        try:
            if self._slide_cache is None:
                self._slide_cache = OpenSlideCache(self.cache_mib * 2**20)
            handle.set_cache(self._slide_cache)
        except OpenSlideVersionError:
            pass  # an older library: only max_open_slides bounds the memory

    def _grids(
        self, rows: np.ndarray, names: Sequence[str] | None = None
    ) -> np.ndarray:
        """Target grids of ``rows`` of the underlying table: float32 (len(rows), grid, grid).

        The per-cell maximum over the ``names`` columns (``target_grids`` by default).
        """
        out: np.ndarray | None = None
        names = self.target_grids if names is None else names
        for name in names:
            if name not in self.tiles.column_names:
                continue
            values, valid = self._take_grid(name, rows)
            grids = np.where(valid[:, np.newaxis], values, 0).astype(np.float32) / 255
            out = grids if out is None else np.maximum(out, grids)
        if out is None:
            raise ValueError(
                f"None of the target grids {list(names)} is a column of the tiles"
            )
        return out.reshape(len(rows), self.grid, self.grid)

    def _take_grid(self, name: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One grid column at ``rows`` (as in _embeddings, chunk by chunk).

        Returns the values (len(rows), cells) and which rows have any (not null).
        """
        column = self.tiles.data.column(name)
        offsets = np.cumsum([0, *(len(chunk) for chunk in column.chunks)])
        chunk_of = np.searchsorted(offsets, rows, side="right") - 1
        values = np.zeros((len(rows), self.grid * self.grid), dtype=np.uint8)
        valid = np.zeros(len(rows), dtype=bool)
        for chunk in np.unique(chunk_of):
            selected = np.flatnonzero(chunk_of == chunk)
            taken = column.chunk(int(chunk)).take(
                pa.array(rows[selected] - offsets[chunk])
            )
            values[selected], valid[selected] = _grid_rows(taken, self.grid * self.grid)
        return values, valid


def _grid_rows(array: pa.Array, cells: int) -> tuple[np.ndarray, np.ndarray]:
    """The rows of a grid column: uint8 (len(array), cells) (0 where null), and validity.

    OverlayGrid writes a list, but Ray Data may store such a column as its tensor
    extension — a struct of the row's values (``data``) and shape — in the parquet
    (e.g. after a block with numpy batches); both are read here, as are fixed-size
    lists (earlier OverlayGrid output).
    """
    if isinstance(array, pa.ExtensionArray):
        array = array.storage
    valid = array.is_valid().to_numpy(zero_copy_only=False)
    if pa.types.is_struct(array.type):
        array = pc.struct_field(array, "data")
    # Flattening skips null rows: the values of the valid ones, in order.
    flat = pc.list_flatten(array).to_numpy(zero_copy_only=False)
    n_valid = int(valid.sum())
    if n_valid * cells != len(flat):
        raise ValueError(f"Grid rows with other than {cells} values")
    values = np.zeros((len(array), cells), dtype=np.uint8)
    values[valid] = flat.reshape(n_valid, cells)
    return values, valid
