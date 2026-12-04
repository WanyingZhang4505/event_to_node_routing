"""
hier_st_prep.py
===============
Raw records with hierarchy attributes  ->  inputs for a temporal GNN.

Pipeline (each step is a function you can call on its own):

    raw long table / wide table
      1. panel_from_long / panel_from_wide   regular time grid, one column per bottom node
         panel_from_nixtla                   Nixtla (Y_df, S_df, tags) -> panel + given hierarchy
      2. prepare()
           - missing values + supervision mask  (y never has NaN; mask says what to train on)
           - train / val / test split           (time-step boundaries, chronological)
           - optional filtering of dead series  (decided on TRAIN only)
           - build_hierarchy()                  S (summing matrix) + per-level assignment
                                                matrices in the HiGP `selects` format
           - covariates                         u: time-only, x: node-level
           - build_graph()                      bottom-level graph from TRAIN only
      3. HierSTData                              container: save / load / check / y_all / tree_edges
      4. WindowDataset                           sliding windows (works with torch DataLoader)
      5. to_tsl_dataset                          wrapper for the tsl copy bundled with HiGP
      6. load_m5                                 adapter for the raw M5 csv files

Only numpy / pandas / scipy are required; torch and tsl are imported lazily inside
the adapters that need them.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

SEP = "/"            # separator used to build path ids, e.g. "CA/CA_1/FOODS/FOODS_1/FOODS_1_001"
TOTAL = "__total__"  # id of the root node


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class PrepConfig:
    hierarchy_cols: Optional[Sequence[str]]  # ordered top -> bottom; the LAST column defines the bottom
                                           # level. None when the hierarchy is given (e.g. Nixtla S_df)
    time_col: str = "date"
    target_col: str = "y"
    freq: str = "D"                        # regular grid the records are bucketed to
    target_agg: str = "sum"                # how records inside one (bottom node, time bucket) are combined
    covariate_aggs: dict = field(default_factory=dict)  # node-level covariates, e.g. {"price": "mean"}
    missing: str = "zero"                  # "zero": no record = a true 0  (sales, counts)
                                           # "nan" : no record = not observed (sensors)
    supervise_from: Optional[str] = "first_nonzero"  # "first_nonzero" | "first_record" | None
    val_frac: float = 0.1                  # same arithmetic as tsl's TemporalSplitter
    test_frac: float = 0.2
    val_len: Optional[int] = None          # explicit lengths in time steps; override the fractions
    test_len: Optional[int] = None
    min_train_nonzero_frac: float = 0.0    # drop bottom series almost always 0 in TRAIN (0 = keep all)
    collapse_redundant_levels: bool = True # drop levels that are 1-to-1 with the level above / below
    standardize_x: bool = True             # standardize non-binary node covariates with TRAIN stats
    calendar_features: bool = True         # day-of-week / day-of-year encodings from the time index


# =============================================================================
# Step 1: raw records -> regular panel (T x N_bottom)
# =============================================================================
@dataclass
class Panel:
    time_index: pd.DatetimeIndex           # (T,) regular grid
    values: np.ndarray                     # (T, Nb) float32, NaN = no record in that bucket
    attrs: pd.DataFrame                    # (Nb, L) hierarchy attributes, index = bottom path id
    covariates: dict = field(default_factory=dict)  # name -> (T, Nb) float32, NaN allowed
    active: Optional[np.ndarray] = None    # (T, Nb) bool, explicit "series is live" indicator (optional)


def _path(frame: pd.DataFrame, cols: Sequence[str], depth: int) -> np.ndarray:
    """Path id made of the first `depth` hierarchy columns."""
    p = frame[cols[0]].astype(str)
    for c in cols[1:depth]:
        p = p + SEP + frame[c].astype(str)
    return p.to_numpy()


def _clean_keys(frame: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    for c in cols:
        frame[c] = frame[c].astype(str).str.strip()
        if frame[c].str.contains(SEP, regex=False).any():
            raise ValueError(f"Column '{c}' contains the separator '{SEP}'; change SEP.")
    return frame


def panel_from_long(df: pd.DataFrame, cfg: PrepConfig) -> Panel:
    """Long table: one row per record (time, hierarchy attributes, target, covariates).
    Several rows may fall in the same (bottom node, time bucket); they are aggregated."""
    cols = list(cfg.hierarchy_cols)
    need = [cfg.time_col, cfg.target_col, *cols, *cfg.covariate_aggs]
    missing_cols = [c for c in need if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing columns: {missing_cols}")

    d = df[need].copy()
    d[cfg.time_col] = pd.to_datetime(d[cfg.time_col])
    n0 = len(d)
    d = d.dropna(subset=[cfg.time_col, *cols])
    if len(d) < n0:
        warnings.warn(f"Dropped {n0 - len(d)} rows with missing time or hierarchy keys.")
    d = _clean_keys(d, cols)
    d["_node"] = _path(d, cols, len(cols))

    g = d.groupby(["_node", pd.Grouper(key=cfg.time_col, freq=cfg.freq)])
    if cfg.target_agg == "sum":
        tgt = g[cfg.target_col].sum(min_count=1)   # an all-NaN bucket stays NaN
    else:
        tgt = g[cfg.target_col].agg(cfg.target_agg)
    wide = tgt.unstack(0)
    grid = pd.date_range(wide.index.min(), wide.index.max(), freq=cfg.freq)
    nodes = np.sort(wide.columns.to_numpy())
    wide = wide.reindex(index=grid, columns=nodes)

    covs = {}
    for c, how in cfg.covariate_aggs.items():
        covs[c] = (g[c].agg(how).unstack(0).reindex(index=grid, columns=nodes)
                   .to_numpy(np.float32))

    attrs = d.drop_duplicates("_node").set_index("_node")[cols].loc[nodes]
    return Panel(time_index=grid, values=wide.to_numpy(np.float32), attrs=attrs, covariates=covs)


def panel_from_wide(values: np.ndarray, time_index, attrs: pd.DataFrame,
                    hierarchy_cols: Sequence[str], covariates: Optional[dict] = None,
                    active: Optional[np.ndarray] = None) -> Panel:
    """Data that is already one column per bottom series (e.g. M5).
    values: (T, Nb); attrs: (Nb, >=L) with the hierarchy columns, same column order as values."""
    cols = list(hierarchy_cols)
    time_index = pd.DatetimeIndex(time_index)
    if time_index.inferred_freq is None:
        raise ValueError("time_index is not regular; resample first (or use panel_from_long).")
    attrs = _clean_keys(attrs[cols].copy().reset_index(drop=True), cols)
    ids = _path(attrs, cols, len(cols))
    if len(set(ids)) != len(ids):
        raise ValueError("Bottom ids are not unique: the hierarchy columns do not identify a series.")
    order = np.argsort(ids, kind="stable")
    attrs = attrs.iloc[order].set_index(pd.Index(ids[order], name="_node"))
    covs = {k: np.asarray(v, np.float32)[:, order] for k, v in (covariates or {}).items()}
    act = None if active is None else np.asarray(active, bool)[:, order]
    return Panel(time_index=pd.DatetimeIndex(time_index, freq=time_index.inferred_freq),
                 values=np.asarray(values, np.float32)[:, order], attrs=attrs,
                 covariates=covs, active=act)


# =============================================================================
# Step 2a: hierarchy -> S and per-level assignment matrices
# =============================================================================
def build_hierarchy(attrs: pd.DataFrame, cols: Sequence[str], collapse: bool = True) -> dict:
    """Tree defined by path prefixes of `cols` (so equal names under different parents stay
    distinct). Nodes are ordered top -> bottom; the bottom block follows attrs' row order,
    which must be sorted by path id (panel_* functions guarantee it).

    Returns node_ids, node_level, parent, S (N_all x Nb, 0/1), selects, level_names, where
    selects = [None, A_L, ..., A_1] bottom-up and A_l (N_l x N_{l-1}) maps each node of level l
    to its parent: the same layout as `selects` inside HiGP's MinCutHierarchyBuilder."""
    cols = list(cols)
    L, Nb = len(cols), len(attrs)
    codes, uniq = {0: np.zeros(Nb, np.int64)}, {0: np.array([TOTAL])}
    for depth in range(1, L + 1):
        uniq[depth], codes[depth] = np.unique(_path(attrs, cols, depth), return_inverse=True)
    n = {d: len(uniq[d]) for d in uniq}
    if n[L] != Nb:
        raise ValueError("Bottom paths are not unique.")
    if not np.array_equal(uniq[L], attrs.index.to_numpy()):
        raise ValueError("attrs must be sorted by bottom path id.")

    # a level identical to its neighbour (every node has exactly one child) only duplicates series
    keep = [0] + [d for d in range(1, L)
                  if not collapse or (n[d] > n[d - 1] and n[d] < n[L])] + [L]
    dropped = [cols[d - 1] for d in range(1, L) if d not in keep]
    if dropped:
        warnings.warn(f"Collapsed redundant levels (1-to-1 with a neighbour): {dropped}")

    node_ids, node_level, offset = [], [], {}
    for k, d in enumerate(keep):
        offset[d] = len(node_ids)
        node_ids += uniq[d].tolist()
        node_level += [k] * n[d]
    N = len(node_ids)

    rows = np.concatenate([offset[d] + codes[d] for d in keep])
    S = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, np.tile(np.arange(Nb), len(keep)))),
                      shape=(N, Nb))

    parent = -np.ones(N, np.int64)
    selects = [None]
    for child, par in zip(keep[::-1][:-1], keep[::-1][1:]):
        rep = np.empty(n[child], np.int64)
        rep[codes[child]] = np.arange(Nb)            # any bottom node under each child node
        pc = codes[par][rep]                         # parent index (within the parent level)
        selects.append(sp.csr_matrix((np.ones(n[child], np.float32), (np.arange(n[child]), pc)),
                                     shape=(n[child], n[par])))
        parent[offset[child] + np.arange(n[child])] = offset[par] + pc
        singles = int((np.bincount(pc, minlength=n[par]) == 1).sum())
        if singles:
            warnings.warn(f"{singles} node(s) at level '{cols[par - 1] if par else 'total'}' have "
                          "a single child: duplicated series (singular W for MinT).")

    return dict(node_ids=node_ids, node_level=np.asarray(node_level, np.int64), parent=parent,
                S=S, selects=selects,
                level_names=["total"] + [cols[d - 1] for d in keep[1:]])


def hierarchy_from_S(S, node_ids: Sequence[str], levels: Sequence[Sequence[str]],
                     level_names: Optional[Sequence[str]] = None) -> dict:
    """Same output as build_hierarchy, but from a GIVEN summing matrix (e.g. Nixtla's S_df).

    S: (N, Nb) 0/1, rows = node_ids ordered level by level, top -> bottom, bottom block = identity.
    levels: node ids of each level, top -> bottom (Nixtla `tags` values, in order).
    Raises if a level does not partition the bottom series or is not nested in the level above
    (a grouped / cross-classified structure is not a tree, so it has no HiGP `selects`)."""
    S = (sp.csr_matrix(S, dtype=np.float32) if sp.issparse(S)
         else sp.csr_matrix(np.asarray(S, dtype=np.float32)))
    node_ids = [str(n) for n in node_ids]
    levels = [[str(n) for n in lvl] for lvl in levels]
    if [n for lvl in levels for n in lvl] != node_ids:
        raise ValueError("node_ids must be ordered level by level (top -> bottom) as in `levels`.")
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("node ids must be unique across levels.")
    N, Nb = S.shape
    if N != len(node_ids) or len(levels[-1]) != Nb:
        raise ValueError("S shape does not match node_ids / bottom level.")
    if (S[-Nb:] != sp.identity(Nb, format="csr", dtype=np.float32)).nnz:
        raise ValueError("The bottom block of S must be the identity.")
    if not np.isin(S.data, [0.0, 1.0]).all():
        raise ValueError("S must be 0/1.")

    sizes = [len(lvl) for lvl in levels]
    off = np.cumsum([0] + sizes)
    for k in range(len(levels)):
        cover = np.asarray(S[off[k]:off[k + 1]].sum(0)).ravel()
        if not np.all(cover == 1):
            raise ValueError(f"Level {k} does not partition the bottom series "
                             "(grouped/overlapping structure, not a tree).")
    if sizes[0] != 1:
        raise ValueError("The top level must be a single root node.")

    parent = -np.ones(N, np.int64)
    selects = [None]
    for k in range(len(levels) - 1, 0, -1):            # child level k -> parent level k-1
        C, P = S[off[k]:off[k + 1]], S[off[k - 1]:off[k]]
        shared = (C @ P.T).toarray()                    # leaves shared by child i and parent j
        leaves = np.asarray(C.sum(1)).ravel()
        pc = shared.argmax(1)
        if not np.allclose(shared[np.arange(sizes[k]), pc], leaves):
            raise ValueError(f"Level {k} is not nested in level {k - 1} (not a tree).")
        selects.append(sp.csr_matrix((np.ones(sizes[k], np.float32), (np.arange(sizes[k]), pc)),
                                     shape=(sizes[k], sizes[k - 1])))
        parent[off[k] + np.arange(sizes[k])] = off[k - 1] + pc
        singles = int((np.bincount(pc, minlength=sizes[k - 1]) == 1).sum())
        if singles:
            warnings.warn(f"{singles} node(s) at level {k - 1} have a single child: duplicated "
                          "series (singular W for MinT).")
    names = list(level_names) if level_names is not None else [f"level{k}" for k in range(len(levels))]
    return dict(node_ids=node_ids, node_level=np.repeat(np.arange(len(levels)), sizes).astype(np.int64),
                parent=parent, S=S, selects=selects, level_names=names)


def _nixtla_S(S_df, id_col: str = "unique_id"):
    """Nixtla summing matrix -> (csr, row ids, bottom ids). Accepts the dense DataFrame of
    datasetsforecast (ids as index), the dense DataFrame of aggregate() (ids in `id_col`) or the
    sparse SMatrix of aggregate(..., sparse_s=True)."""
    if hasattr(S_df, "to_sparse") and hasattr(S_df, "row_labels"):          # SMatrix
        return (sp.csr_matrix(S_df.to_sparse(), dtype=np.float32),
                [str(i) for i in S_df.row_labels], [str(c) for c in S_df.col_labels])
    S = S_df.set_index(id_col) if id_col in S_df.columns else S_df
    return (sp.csr_matrix(S.to_numpy(np.float32)),
            [str(i) for i in S.index], [str(c) for c in S.columns])


def panel_from_nixtla(Y_df: pd.DataFrame, S_df, tags: dict, id_col: str = "unique_id",
                      time_col: str = "ds", target_col: str = "y", rtol: float = 1e-6):
    """Nixtla format (HierarchicalForecast / datasetsforecast) -> (Panel, hierarchy).

    Y_df: long table with all levels; S_df: summing matrix (see _nixtla_S); tags: {level name:
    node ids}, top -> bottom. Only the BOTTOM series go into the panel (NaN where Y_df has no row);
    upper levels are recomputed as S @ bottom after checking that this reproduces Y_df, with absent
    rows counted as 0 (which is how aggregate() sums ragged series)."""
    # aggregate() returns unique_id as the index; datasetsforecast as a column. Normalize to column.
    if id_col not in Y_df.columns and Y_df.index.name == id_col:
        Y_df = Y_df.reset_index()
    S, node_ids, bottom = _nixtla_S(S_df, id_col)
    if node_ids[-len(bottom):] != bottom:
        raise ValueError("S rows must end with the bottom series in the same order as its columns.")
    h = hierarchy_from_S(S, node_ids, list(tags.values()), level_names=list(tags.keys()))

    N, Nb = S.shape
    n_agg = N - Nb
    codes = pd.Categorical(Y_df[id_col].astype(str), categories=node_ids).codes
    if (codes < 0).any():
        raise ValueError("Y_df contains series that are not in S.")
    ds = pd.DatetimeIndex(pd.to_datetime(Y_df[time_col]))
    uniq = ds.unique().sort_values()
    freq = pd.infer_freq(uniq)
    if freq is None:
        raise ValueError("Time index is not regular.")
    grid = pd.date_range(uniq[0], uniq[-1], freq=freq)
    tpos = grid.get_indexer(ds)
    yv = Y_df[target_col].to_numpy(np.float64)
    if np.isnan(yv).any():
        raise ValueError("Y_df has NaN targets.")

    is_b = codes >= n_agg
    bottom_vals = np.full((len(grid), Nb), np.nan, np.float32)
    bottom_vals[tpos[is_b], codes[is_b] - n_agg] = yv[is_b]
    agg_vals = np.zeros((len(grid), n_agg))
    agg_vals[tpos[~is_b], codes[~is_b]] = yv[~is_b]
    if np.count_nonzero(~np.isnan(bottom_vals)) != int(is_b.sum()):
        raise ValueError("Duplicate (series, time) rows in Y_df.")
    missing = set(range(N)) - set(np.unique(codes).tolist())
    if missing:
        raise ValueError(f"{len(missing)} series of S have no rows in Y_df.")

    expected = np.asarray(S[:n_agg] @ np.nan_to_num(bottom_vals, nan=0.0).T.astype(np.float64)).T
    err = float(np.abs(agg_vals - expected).max()) if n_agg else 0.0
    if err > rtol * max(1.0, float(np.abs(expected).max())):
        raise ValueError(f"Y_df is not coherent with S (max abs error {err:.3g}).")

    attrs = pd.DataFrame(index=pd.Index(bottom, name="_node"))
    return Panel(time_index=grid, values=bottom_vals, attrs=attrs), h


# =============================================================================
# Step 2b: covariates
# =============================================================================
def time_features(index: pd.DatetimeIndex) -> tuple[np.ndarray, list]:
    """Calendar encodings that only depend on time (known in advance)."""
    step = index[1] - index[0] if len(index) > 1 else pd.Timedelta("1D")
    feats, names = [], []
    if step < pd.Timedelta("1D"):
        frac = np.asarray(index.hour * 3600 + index.minute * 60 + index.second) / 86400.0
        feats += [np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac)]
        names += ["tod_sin", "tod_cos"]
    if step <= pd.Timedelta("1D"):
        dow = np.eye(7)[np.asarray(index.dayofweek)]
        feats += list(dow.T)
        names += [f"dow_{i}" for i in range(7)]
    doy = (np.asarray(index.dayofyear) - 1) / 365.25
    feats += [np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy)]
    names += ["doy_sin", "doy_cos"]
    return np.stack(feats, axis=1).astype(np.float32), names


def _ffill_time(a: np.ndarray) -> np.ndarray:
    """Forward fill along axis 0 (past values only, no look-ahead)."""
    T = a.shape[0]
    flat = a.reshape(T, -1)
    idx = np.where(~np.isnan(flat), np.arange(T)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = flat[idx, np.arange(flat.shape[1])[None, :]]
    return out.reshape(a.shape)


# =============================================================================
# Step 2c: bottom-level graph (TRAIN period only)
# =============================================================================
def _unit_columns(y: np.ndarray, mask: np.ndarray, smooth: Optional[int]) -> np.ndarray:
    """Center each series on its valid steps, zero the invalid ones, L2-normalize.
    z.T @ z is then a (masked) Pearson-style similarity."""
    z = y.astype(np.float32)
    if smooth:
        z = pd.DataFrame(z).rolling(smooth, min_periods=1).mean().to_numpy(np.float32)
    m = mask.astype(np.float32)
    mu = (z * m).sum(0) / np.maximum(m.sum(0), 1)
    z = (z - mu) * m
    norm = np.linalg.norm(z, axis=0)
    ok = norm > 1e-8
    z[:, ok] /= norm[ok]
    z[:, ~ok] = 0.0
    return z


def _topk_edges(z: np.ndarray, k: int, members: Optional[np.ndarray] = None, block: int = 1024):
    """Incoming top-k neighbours by similarity (positive similarities only)."""
    idx = np.arange(z.shape[1]) if members is None else members
    zz = z[:, idx]
    n = len(idx)
    k = min(k, n - 1)
    src, dst, w = [], [], []
    if k <= 0:
        return src, dst, w
    for s in range(0, n, block):
        sim = zz[:, s:s + block].T @ zz                       # (blk, n)
        r = np.arange(sim.shape[0])
        sim[r, s + r] = -np.inf                               # no self loops
        nn = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(sim, nn, axis=1)
        keep = val > 0
        dst.append(idx[np.repeat(s + r, k)[keep.ravel()]])
        src.append(idx[nn.ravel()[keep.ravel()]])
        w.append(val.ravel()[keep.ravel()])
    return src, dst, w


def build_graph(y: np.ndarray, mask: np.ndarray, train: tuple, method: str = "knn", k: int = 10,
                groups: Optional[np.ndarray] = None, smooth: Optional[int] = None):
    """Bottom-level graph, using ONLY the training time range `train = (start, end)`.

    method:
      "knn"          k most similar series anywhere (data-driven; hierarchy stays in S only)
      "sibling_knn"  k most similar series within the same parent group (`groups`)
      "sibling_full" clique inside each parent group (weight 1); only for small groups
      "none"         no edges
    Returns edge_index (2, E) int64 [row 0 = source, row 1 = target] and edge_weight (E,),
    symmetrized with max(w_ij, w_ji)."""
    Nb = y.shape[1]
    if method == "none":
        return np.zeros((2, 0), np.int64), np.zeros(0, np.float32)
    a, b = train
    src, dst, w = [], [], []
    if method == "sibling_full":
        for g in np.unique(groups):
            mem = np.flatnonzero(groups == g)
            if len(mem) > 500:
                warnings.warn(f"Group of size {len(mem)}: clique has {len(mem) ** 2} edges.")
            ii, jj = np.meshgrid(mem, mem)
            off = ii != jj
            src.append(ii[off]); dst.append(jj[off]); w.append(np.ones(off.sum(), np.float32))
    else:
        z = _unit_columns(y[a:b], mask[a:b], smooth)
        if method == "knn":
            s_, d_, w_ = _topk_edges(z, k)
            src += s_; dst += d_; w += w_
        elif method == "sibling_knn":
            if groups is None:
                raise ValueError("sibling_knn needs `groups`.")
            for g in np.unique(groups):
                s_, d_, w_ = _topk_edges(z, k, members=np.flatnonzero(groups == g))
                src += s_; dst += d_; w += w_
        else:
            raise ValueError(f"Unknown graph method '{method}'.")
    if not src:
        return np.zeros((2, 0), np.int64), np.zeros(0, np.float32)
    A = sp.coo_matrix((np.concatenate(w).astype(np.float32),
                       (np.concatenate(src), np.concatenate(dst))), shape=(Nb, Nb)).tocsr()
    A = A.maximum(A.T).tocoo()
    isolated = Nb - np.unique(np.r_[A.row, A.col]).size
    if isolated:
        warnings.warn(f"{isolated} bottom node(s) have no edges.")
    return np.vstack([A.row, A.col]).astype(np.int64), A.data.astype(np.float32)


# =============================================================================
# Container
# =============================================================================
@dataclass
class HierSTData:
    time_index: pd.DatetimeIndex     # (T,)
    y: np.ndarray                    # (T, Nb) float32 bottom target, ORIGINAL scale, no NaN
    mask: np.ndarray                 # (T, Nb) bool  True = use as a training / evaluation target
    observed: np.ndarray             # (T, Nb) bool  True = real value (False = imputed for input only)
    node_ids: list                   # (N,) path ids, top -> bottom; bottom block = columns of y
    node_level: np.ndarray           # (N,) 0 = total ... last = bottom
    parent: np.ndarray               # (N,) index of the parent node, -1 for the root
    level_names: list
    S: sp.csr_matrix                 # (N, Nb) 0/1 summing matrix
    selects: list                    # [None, A_L, ..., A_1] HiGP layout, A_l sparse (N_l, N_{l-1})
    u: np.ndarray                    # (T, F) time-only covariates
    u_names: list
    x: Optional[np.ndarray] = None   # (T, Nb, C) node-level covariates (NaN-free)
    x_names: list = field(default_factory=list)
    split: dict = field(default_factory=dict)   # name -> (start, end) time steps, end exclusive
    edge_index: Optional[np.ndarray] = None     # (2, E) bottom graph
    edge_weight: Optional[np.ndarray] = None    # (E,)
    freq: str = "D"
    stats: dict = field(default_factory=dict)

    # ---- sizes ---------------------------------------------------------------
    @property
    def n_bottom(self) -> int:
        return self.y.shape[1]

    @property
    def level_sizes(self) -> list:
        return np.bincount(self.node_level).tolist()

    @property
    def bottom_ids(self) -> list:
        return self.node_ids[-self.n_bottom:]

    def level_slice(self, level: int) -> slice:
        idx = np.flatnonzero(self.node_level == level)
        return slice(int(idx[0]), int(idx[-1]) + 1)

    # ---- full hierarchy ------------------------------------------------------
    def y_all(self) -> np.ndarray:
        """(T, N) all levels, sum-coherent by construction: y_all = (S @ y_bottom^T)^T."""
        return np.asarray(self.S @ self.y.T, dtype=np.float32).T

    def mask_all(self, min_coverage: float = 1.0) -> np.ndarray:
        """(T, N). Aggregates: valid if >= min_coverage of their leaves hold real (non-imputed)
        values. Bottom: the supervision mask."""
        agg = self.S[:-self.n_bottom]
        leaves = np.asarray(agg.sum(1)).ravel()
        cov = np.asarray(agg @ self.observed.T.astype(np.float32)).T / leaves
        return np.concatenate([cov >= min_coverage - 1e-9, self.mask], axis=1)

    def x_all(self) -> Optional[np.ndarray]:
        """(T, N, C) node covariates for all levels, aggregates = mean over leaves
        (the rule HiGP's HierarchyEncoder applies to exogenous inputs)."""
        if self.x is None:
            return None
        T, Nb, C = self.x.shape
        leaves = np.asarray(self.S.sum(1)).ravel()
        Sm = sp.diags(1.0 / leaves) @ self.S
        flat = self.x.transpose(1, 0, 2).reshape(Nb, T * C)
        return np.asarray(Sm @ flat, np.float32).reshape(-1, T, C).transpose(1, 0, 2)

    def tree_edges(self):
        """Graph over ALL nodes from the tree: edge_type 0 = child->parent, 1 = parent->child."""
        child = np.flatnonzero(self.parent >= 0)
        par = self.parent[child]
        ei = np.concatenate([np.stack([child, par]), np.stack([par, child])], axis=1)
        et = np.r_[np.zeros(len(child)), np.ones(len(child))].astype(np.int64)
        return ei.astype(np.int64), et

    # ---- HiGP helpers ----------------------------------------------------------
    def higp_selects(self) -> list:
        """Dense [None, A_L, ..., A_1] (wrap each with torch.as_tensor). Feeding these instead
        of the MinCut outputs gives HiGP the fixed, natural hierarchy."""
        return [None] + [A.toarray() for A in self.selects[1:]]

    def higp_model_kwargs(self) -> dict:
        """`levels` and `n_clusters` matching this hierarchy (bottom-up, total excluded)."""
        sizes = self.level_sizes
        return dict(levels=len(sizes), n_clusters=sizes[1:-1][::-1])

    # ---- checks ----------------------------------------------------------------
    def check(self) -> bool:
        T, Nb = self.y.shape
        assert self.mask.shape == self.observed.shape == (T, Nb)
        assert np.isfinite(self.y).all(), "y contains NaN/inf"
        assert len(self.node_ids) == self.S.shape[0] == len(self.node_level) == len(self.parent)
        assert (self.S[-Nb:] != sp.identity(Nb, format="csr", dtype=np.float32)).nnz == 0
        # chaining the per-level assignments must give back the aggregate rows of S
        prod, rows = self.selects[1], [self.selects[1]]
        for A in self.selects[2:]:
            prod = prod @ A
            rows.append(prod)
        agg = sp.vstack([R.T for R in rows[::-1]]).tocsr()
        assert (agg != self.S[:-Nb]).nnz == 0, "selects do not reproduce S"
        # every bottom node has exactly one ancestor per level
        assert np.all(np.asarray(self.S.sum(0)).ravel() == len(self.level_sizes))
        # parent pointers go exactly one level up
        nz = self.parent >= 0
        assert np.all(self.node_level[self.parent[nz]] == self.node_level[nz] - 1)
        if self.x is not None:
            assert self.x.shape[:2] == (T, Nb) and np.isfinite(self.x).all()
        if self.edge_index is not None and self.edge_index.size:
            assert self.edge_index.max() < Nb
        return True

    # ---- persistence -----------------------------------------------------------
    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        arrays = dict(y=self.y, mask=self.mask, observed=self.observed,
                      node_level=self.node_level, parent=self.parent, u=self.u)
        if self.x is not None:
            arrays["x"] = self.x
        if self.edge_index is not None:
            arrays["edge_index"], arrays["edge_weight"] = self.edge_index, self.edge_weight
        np.savez_compressed(path / "arrays.npz", **arrays)
        sp.save_npz(path / "S.npz", self.S)
        for i, A in enumerate(self.selects[1:], start=1):
            sp.save_npz(path / f"select_{i}.npz", A)
        meta = dict(node_ids=self.node_ids, level_names=self.level_names, u_names=self.u_names,
                    x_names=self.x_names, split={k: list(v) for k, v in self.split.items()},
                    freq=self.freq, n_selects=len(self.selects) - 1, stats=self.stats,
                    time_index=[t.isoformat() for t in self.time_index])
        (path / "meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path) -> "HierSTData":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        arr = np.load(path / "arrays.npz")
        return cls(time_index=pd.DatetimeIndex(meta["time_index"], freq=meta["freq"]),
                   y=arr["y"], mask=arr["mask"], observed=arr["observed"],
                   node_ids=meta["node_ids"], node_level=arr["node_level"], parent=arr["parent"],
                   level_names=meta["level_names"], S=sp.load_npz(path / "S.npz").tocsr(),
                   selects=[None] + [sp.load_npz(path / f"select_{i}.npz").tocsr()
                                     for i in range(1, meta["n_selects"] + 1)],
                   u=arr["u"], u_names=meta["u_names"],
                   x=arr["x"] if "x" in arr else None, x_names=meta["x_names"],
                   split={k: tuple(v) for k, v in meta["split"].items()},
                   edge_index=arr["edge_index"] if "edge_index" in arr else None,
                   edge_weight=arr["edge_weight"] if "edge_weight" in arr else None,
                   freq=meta["freq"], stats=meta["stats"])


# =============================================================================
# Step 2: orchestration
# =============================================================================
def temporal_split(T: int, val_frac: float, test_frac: float,
                   val_len: Optional[int] = None, test_len: Optional[int] = None) -> dict:
    test_len = int(test_frac * T) if test_len is None else int(test_len)
    val_len = int(val_frac * (T - test_len)) if val_len is None else int(val_len)
    t_val, t_test = T - test_len - val_len, T - test_len
    if t_val <= 0:
        raise ValueError("val + test are longer than the series.")
    return {"train": (0, t_val), "val": (t_val, t_test), "test": (t_test, T)}


def prepare(panel: Panel, cfg: PrepConfig, u_extra: Optional[pd.DataFrame] = None,
            graph: str = "knn", k: int = 10, smooth: Optional[int] = None,
            hierarchy: Optional[dict] = None) -> HierSTData:
    """hierarchy: a prebuilt hierarchy (e.g. from panel_from_nixtla); otherwise it is built from
    cfg.hierarchy_cols."""
    raw = panel.values
    T = raw.shape[0]
    has_record = ~np.isnan(raw)

    # --- values and masks ---------------------------------------------------------
    if cfg.missing == "zero":            # no record means the quantity really was 0
        y = np.nan_to_num(raw, nan=0.0)
        observed = np.ones_like(has_record)
    elif cfg.missing == "nan":           # no record means unknown: impute for INPUT only
        y = np.nan_to_num(_ffill_time(raw), nan=0.0)
        observed = has_record
    else:
        raise ValueError("cfg.missing must be 'zero' or 'nan'")

    if panel.active is not None:
        active = panel.active
    elif cfg.supervise_from == "first_nonzero":
        active = np.logical_or.accumulate(np.nan_to_num(raw) != 0, axis=0)
    elif cfg.supervise_from == "first_record":
        active = np.logical_or.accumulate(has_record, axis=0)
    else:
        active = np.ones_like(has_record)
    mask = observed & active

    # --- split (chronological) --------------------------------------------------------
    split = temporal_split(T, cfg.val_frac, cfg.test_frac, cfg.val_len, cfg.test_len)
    tr = slice(*split["train"])

    # --- filter bottom series, decided on TRAIN only ----------------------------------
    n_train_active = mask[tr].sum(0)
    if (n_train_active == 0).any():
        warnings.warn(f"{int((n_train_active == 0).sum())} series have no valid TRAIN step "
                      "(cold start in val/test).")
    keep = np.ones(raw.shape[1], bool)
    if cfg.min_train_nonzero_frac > 0 and hierarchy is not None:
        raise ValueError("Filtering bottom series would change a given hierarchy; filter before.")
    if cfg.min_train_nonzero_frac > 0:
        nz = ((y[tr] != 0) & mask[tr]).sum(0) / np.maximum(n_train_active, 1)
        keep = nz >= cfg.min_train_nonzero_frac
        warnings.warn(f"Filter kept {int(keep.sum())}/{len(keep)} bottom series; aggregates are "
                      "rebuilt from the kept series only.")
    attrs = panel.attrs.iloc[np.flatnonzero(keep)]
    y, mask, observed = y[:, keep], mask[:, keep], observed[:, keep]

    # --- hierarchy ----------------------------------------------------------------------
    if hierarchy is not None:
        h = hierarchy
        if h["node_ids"][-attrs.shape[0]:] != [str(i) for i in attrs.index]:
            raise ValueError("Bottom nodes of the given hierarchy do not match the panel columns.")
    else:
        h = build_hierarchy(attrs, cfg.hierarchy_cols, collapse=cfg.collapse_redundant_levels)

    # --- covariates ---------------------------------------------------------------------
    if cfg.calendar_features:
        u, u_names = time_features(panel.time_index)
    else:
        u, u_names = np.zeros((T, 0), np.float32), []
    if u_extra is not None:
        ue = u_extra.reindex(panel.time_index).fillna(0.0)
        u = np.concatenate([u, ue.to_numpy(np.float32)], axis=1)
        u_names += [str(c) for c in ue.columns]

    x, x_names, stats = None, [], {}
    if panel.covariates:
        chans = []
        for name, val in panel.covariates.items():
            v = val[:, keep].astype(np.float32)
            valid_tr = v[tr][~np.isnan(v[tr])]
            binary = valid_tr.size > 0 and np.isin(valid_tr, [0.0, 1.0]).all()
            v = _ffill_time(v)                               # past values only
            if cfg.standardize_x and not binary and valid_tr.size:
                mu, sd = float(valid_tr.mean()), float(valid_tr.std() + 1e-8)
                v = (v - mu) / sd
                stats[name] = dict(mean=mu, std=sd)
            chans.append(np.nan_to_num(v, nan=0.0))         # before first value -> train mean
            x_names.append(name)
        x = np.stack(chans, axis=-1)

    # --- graph (bottom level, TRAIN only) -------------------------------------------------
    groups = h["parent"][-attrs.shape[0]:]                   # parent of each bottom node
    ei, ew = build_graph(y, mask, split["train"], method=graph, k=k, groups=groups, smooth=smooth)

    data = HierSTData(time_index=panel.time_index, y=y.astype(np.float32), mask=mask,
                      observed=observed, node_ids=h["node_ids"], node_level=h["node_level"],
                      parent=h["parent"], level_names=h["level_names"], S=h["S"],
                      selects=h["selects"], u=u, u_names=u_names, x=x, x_names=x_names,
                      split=split, edge_index=ei, edge_weight=ew,
                      freq=cfg.freq, stats=stats)
    data.check()
    return data


# =============================================================================
# Step 4: sliding windows (plain numpy -> torch DataLoader friendly)
# =============================================================================
class WindowDataset:
    """Forecast origin t: input steps [t-W, t), target steps [t, t+H).
    A window belongs to a split if its TARGET lies inside the split; its input may reach back
    into earlier splits (past data are known at forecast time).

    item["x"]: (W, N, 2 + C) = [scaled target, mask, node covariates]
    item["u"], item["u_future"]: (W, F), (H, F) time covariates (future calendar is known)
    item["y"], item["mask"]: (H, N) target in ORIGINAL scale and its mask
    Scaling statistics come from the TRAIN range only (self.mu / self.sd, per node)."""

    def __init__(self, data: HierSTData, split: str = "train", window: int = 28,
                 horizon: int = 7, stride: int = 1, levels: str = "bottom"):
        a, b = data.split[split]
        self.W, self.H = window, horizon
        self.origins = np.arange(max(a, window), b - horizon + 1, stride)
        if levels == "all":
            self.Y, self.M, self.X = data.y_all(), data.mask_all(), data.x_all()
        elif levels == "bottom":
            self.Y, self.M, self.X = data.y, data.mask, data.x
        else:
            raise ValueError("levels must be 'bottom' or 'all'")
        ta, tb = data.split["train"]
        yt, mt = self.Y[ta:tb], self.M[ta:tb].astype(np.float32)
        cnt = np.maximum(mt.sum(0), 1)
        self.mu = (yt * mt).sum(0) / cnt
        sd = np.sqrt((((yt - self.mu) ** 2) * mt).sum(0) / cnt)
        self.sd = np.where(sd > 1e-8, sd, 1.0).astype(np.float32)
        self.u = data.u

    def __len__(self) -> int:
        return len(self.origins)

    def scale(self, y):
        return (y - self.mu) / self.sd

    def inverse(self, y_scaled):
        return y_scaled * self.sd + self.mu

    def __getitem__(self, i: int) -> dict:
        t, W, H = int(self.origins[i]), self.W, self.H
        feats = [self.scale(self.Y[t - W:t])[..., None], self.M[t - W:t, :, None]]
        if self.X is not None:
            feats.append(self.X[t - W:t])
        return {"x": np.concatenate(feats, axis=-1).astype(np.float32),
                "u": self.u[t - W:t], "u_future": self.u[t:t + H],
                "y": self.Y[t:t + H].astype(np.float32), "mask": self.M[t:t + H], "t": t}


# =============================================================================
# Step 5: tsl / HiGP adapter  (needs torch + the tsl copy shipped in the HiGP repo)
# =============================================================================
def to_tsl_dataset(data: HierSTData, name: str = "HierST"):
    """tsl DatetimeDataset over the BOTTOM level (HiGP builds upper levels itself).

    Usage in HiGP's experiments/run_benchmark.py:
        dataset = to_tsl_dataset(HierSTData.load("prepared/m5_ca1_foods"))
        covariates = dict(u=dataset.exog())                      # (T, N, F)
        ...
        adj = dataset.get_connectivity(method="pearson", knn=10, include_self=False,
                                       layout="edge_index", train_slice=dm.train_slice)
    method: "precomputed" (graph from prepare()), "pearson" or "correntropy" (recomputed on
    tsl's exact train_slice; correntropy takes scaling="node" (default) or "global")."""
    from tsl.datasets.prototypes import DatetimeDataset
    from tsl.ops import similarities as sims

    class HierTabularDataset(DatetimeDataset):
        similarity_options = {"precomputed", "pearson", "correntropy"}

        def __init__(self):
            target = pd.DataFrame(data.y, index=data.time_index, columns=data.bottom_ids)
            super().__init__(target=target, mask=data.mask, similarity_score="precomputed",
                             temporal_aggregation="sum", spatial_aggregation="sum",
                             default_splitting_method="temporal", name=name)
            self.hier = data   # S, selects, node ids, ... for a fixed-S HiGP variant

        def exog(self) -> Optional[np.ndarray]:
            """(T, N, F) time features + node covariates, or None if there are none."""
            T, Nb = data.y.shape
            u = np.broadcast_to(data.u[:, None, :], (T, Nb, data.u.shape[1]))
            parts = [u] if data.x is None else [u, data.x]
            out = np.concatenate(parts, axis=-1).astype(np.float32)
            return out if out.shape[-1] else None

        def compute_similarity(self, method, train_slice=None, gamma=10, period=7,
                               scaling="node", **kwargs):
            Nb = data.n_bottom
            if method == "precomputed":
                A = np.zeros((Nb, Nb), np.float32)
                A[data.edge_index[0], data.edge_index[1]] = data.edge_weight
                return A
            y, m = data.y, data.mask
            if train_slice is None:
                warnings.warn("No train_slice given: similarity uses ALL time steps (leakage).")
            else:
                idx = np.asarray(train_slice.cpu() if hasattr(train_slice, "cpu") else train_slice)
                y, m = y[idx], m[idx]
            if method == "pearson":
                z = _unit_columns(y, m, smooth=None)
                return np.clip(z.T @ z, 0.0, None)
            if method == "correntropy":
                # scaling="global" reproduces tsl's Elergone (UCI electricity, 370 clients):
                # one mean/std for all nodes, so similarity mostly tracks the LEVEL of a series.
                # scaling="node" standardizes each series first, so it tracks the SHAPE.
                if scaling == "global":
                    yv = y[m]
                    ys = (y - yv.mean()) / (yv.std() + 1e-8) * m
                elif scaling == "node":
                    mf = m.astype(np.float32)
                    cnt = np.maximum(mf.sum(0), 1)
                    mu = (y * mf).sum(0) / cnt
                    sd = np.sqrt((((y - mu) ** 2) * mf).sum(0) / cnt)
                    ys = (y - mu) / np.where(sd > 1e-8, sd, 1.0) * m
                else:
                    raise ValueError("scaling must be 'node' or 'global'")
                return sims.correntropy(ys, period=period, mask=m[..., None].astype(np.uint8),
                                        gamma=gamma)
            raise NotImplementedError(method)

    return HierTabularDataset()


# =============================================================================
# Step 6: M5 adapter (raw Kaggle csv files)
# =============================================================================
M5_HIERARCHY = ("state_id", "store_id", "cat_id", "dept_id", "item_id")


def load_m5(root, filters: Optional[dict] = None, hierarchy_cols: Sequence[str] = M5_HIERARCHY,
            sales_file: str = "sales_train_evaluation.csv"):
    """Returns (panel, u_extra) from sales_train_*.csv, calendar.csv and sell_prices.csv.

    - target: daily unit sales per item x store (bottom).
    - active: item has a sell price that week (no price = not on the shelf yet / delisted), so
      leading zeros before launch are kept as 0 for aggregation but excluded from supervision.
    - node covariates: sell_price (weekly, broadcast to days), snap (the item's own state flag).
    - u_extra: event-type indicators (time-only).
    filters: e.g. {"store_id": ["CA_1"], "cat_id": ["FOODS"]}."""
    root = Path(root)
    sales = pd.read_csv(root / sales_file)
    for col, vals in (filters or {}).items():
        sales = sales[sales[col].isin(vals)]
    sales = sales.reset_index(drop=True)
    dcols = [c for c in sales.columns if c.startswith("d_")]

    cal = pd.read_csv(root / "calendar.csv", parse_dates=["date"]).set_index("d").loc[dcols]
    time_index = pd.DatetimeIndex(cal["date"].to_numpy(), freq="D")
    values = sales[dcols].to_numpy(np.float32).T                     # (T, Nb)

    prices = pd.read_csv(root / "sell_prices.csv")
    key = (sales["store_id"] + "|" + sales["item_id"]).to_numpy()
    prices = prices[prices["store_id"].isin(sales["store_id"].unique())
                    & prices["item_id"].isin(sales["item_id"].unique())]
    weekly = (prices.assign(key=prices["store_id"] + "|" + prices["item_id"])
              .pivot(index="wm_yr_wk", columns="key", values="sell_price"))
    daily_price = weekly.reindex(index=cal["wm_yr_wk"].to_numpy(), columns=key).to_numpy(np.float32)
    no_price_sold = (values > 0) & np.isnan(daily_price)
    if no_price_sold.any():
        warnings.warn(f"{int(no_price_sold.sum())} cells have sales but no sell_price; kept active.")
    active = ~np.isnan(daily_price) | (values > 0)

    states = sales["state_id"].to_numpy()
    snap_by_state = {s: cal[f"snap_{s}"].to_numpy(np.float32) for s in np.unique(states)}
    snap = np.stack([snap_by_state[s] for s in states], axis=1)

    ev = pd.DataFrame(index=time_index)
    types = pd.concat([cal["event_type_1"], cal["event_type_2"]]).dropna().unique()
    for t in sorted(types):
        ev[f"event_{t}"] = ((cal["event_type_1"] == t) | (cal["event_type_2"] == t)).to_numpy(np.float32)

    panel = panel_from_wide(values, time_index, sales, hierarchy_cols,
                            covariates={"sell_price": daily_price, "snap": snap}, active=active)
    return panel, ev