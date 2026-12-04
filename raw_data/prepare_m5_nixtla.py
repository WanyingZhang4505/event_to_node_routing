"""
prepare_m5_nixtla.py
====================
M5 prepared with Nixtla's stack, then turned into temporal-GNN inputs.

  1. datasetsforecast.m5.M5               download Nixtla's copy of the M5 files, then load
                                          Y_df (bottom series, long), X_df (calendar + prices) and
                                          the static attributes of each series
  2. hierarchicalforecast.utils.aggregate  strict tree total > state > store > cat > dept > item
                                          -> all levels, sparse S, tags
  3. hier_st_prep                         bottom tensor, mask, S, HiGP selects, train-only graph,
                                          covariates, M5 splits (last 28 days test, 28 before val)

    pip install datasetsforecast hierarchicalforecast
    python prepare_m5_nixtla.py --data-dir ./data --stores CA_1 --out ./prepared/m5_ca1
    python prepare_m5_nixtla.py --data-dir ./data --out ./prepared/m5_full   # 30,490 series, big RAM

With filters (--states/--stores/--cats/--depts) the raw csv files are filtered BEFORE Nixtla's
loader runs: the loader builds one long table of every series and day (~60M rows for the full
data). It processes each series on its own (melt, removal of leading zeros, price join), so
filtering first gives the same rows for the kept series.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from datasetsforecast.m5 import M5
from hierarchicalforecast.utils import aggregate

import hier_st_prep as hp

TREE = ["state_id", "store_id", "cat_id", "dept_id", "item_id"]   # M5 levels 1, 2, 3, 8, 9, 12
EVENT_TYPES = ["Cultural", "National", "Religious", "Sporting"]


def prefilter_raw(data_dir: str, work_dir: str, filters: dict) -> str:
    """Filtered copies of the raw M5 csv files, in the folder layout Nixtla's loader expects."""
    src, dst = Path(data_dir) / "m5" / "datasets", Path(work_dir) / "m5" / "datasets"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "calendar.csv", dst / "calendar.csv")
    kept = None
    for name in ["sales_train_evaluation.csv", "sales_test_evaluation.csv"]:
        df = pd.read_csv(src / name)
        for col, vals in filters.items():
            df = df[df[col].isin(vals)]
        df.to_csv(dst / name, index=False)
        kept = df if kept is None else kept
    prices = pd.read_csv(src / "sell_prices.csv")
    prices = prices[prices["store_id"].isin(kept["store_id"].unique())
                    & prices["item_id"].isin(kept["item_id"].unique())]
    prices.to_csv(dst / "sell_prices.csv", index=False)
    return work_dir


def tree_spec(static: pd.DataFrame, cols=TREE):
    """Nixtla `spec` for the tree, skipping levels that are 1-to-1 with their parent (e.g. a single
    store after filtering). Every level starts with the constant `total` column, as aggregate()
    requires the bottom level to contain all columns used in the spec."""
    n = [1] + [static[cols[:d]].drop_duplicates().shape[0] for d in range(1, len(cols) + 1)]
    keep = [d for d in range(1, len(cols)) if n[-1] > n[d] > n[d - 1]] + [len(cols)]
    return [["total"]] + [["total"] + cols[:d] for d in keep]


def main(data_dir, out_dir, filters, work_dir, k, smooth, window, horizon) -> hp.HierSTData:
    # 1) Nixtla loader ------------------------------------------------------------------------
    M5.download(data_dir)                                    # no-op if already downloaded
    root = prefilter_raw(data_dir, work_dir, filters) if filters else data_dir
    Y_df, X_df, static = M5.load(root, cache=False)          # Nixtla calls `static` S_df
    static = static.astype({c: str for c in ["unique_id", *TREE]})
    print(f"[nixtla] Y_df {Y_df.shape} | X_df {X_df.shape} {list(X_df.columns)} | "
          f"series {len(static)} | {Y_df['ds'].min().date()} .. {Y_df['ds'].max().date()}")

    # 2) hierarchy with HierarchicalForecast -------------------------------------------------
    df = (Y_df[["unique_id", "ds", "y"]].astype({"unique_id": str})
          .merge(static[["unique_id", *TREE]], on="unique_id", how="left"))
    df["total"] = "Total"
    spec = tree_spec(static)
    Y_h, S_h, tags = aggregate(df[["ds", "y", "total", *TREE]], spec, sparse_s=True)
    tags = dict(zip([lvl[-1] for lvl in spec], tags.values()))       # "total", "state_id", ...
    print(f"[aggregate] spec {[lvl[-1] for lvl in spec]} | Y_h {Y_h.shape} | S {S_h.shape} | "
          f"levels {[(name, len(ids)) for name, ids in tags.items()]}")

    # cross-check: building the tree from the attribute columns ourselves gives the same S
    path = static[TREE].agg("/".join, axis=1)
    attrs = static[TREE].set_index(pd.Index(path.to_numpy(), name="_node")).sort_index()
    mine = hp.build_hierarchy(attrs, TREE, collapse=True)
    mine_ids = ["Total" if i == hp.TOTAL else "Total/" + i for i in mine["node_ids"]]
    # aggregate(sparse_s=True) returns a pandas sparse DataFrame (pandas 2.x dropped
    # DataFrame.to_sparse/row_labels); _nixtla_S reads it the same way panel_from_nixtla does.
    S_nix, nix_ids, _ = hp._nixtla_S(S_h)
    assert mine_ids == nix_ids, "node ids differ"
    assert (mine["S"] != S_nix).nnz == 0, "S differs"
    print("[check] aggregate() S == S built from the attribute columns")

    # 3) Nixtla format -> panel + hierarchy (tree + coherence checks inside) ------------------
    panel, hier = hp.panel_from_nixtla(Y_h, S_h, tags)
    panel.active = ~np.isnan(panel.values)   # Nixtla keeps rows from the first sale on, with a price
    T, Nb = panel.values.shape
    bottom_ids = hier["node_ids"][-Nb:]

    # covariates: sell_price and SNAP per series, event types per day
    nix2node = dict(zip(static["unique_id"], "Total/" + path))
    col = pd.Categorical(X_df["unique_id"].astype(str).map(nix2node), categories=bottom_ids).codes
    row = panel.time_index.get_indexer(pd.to_datetime(X_df["ds"]))
    price = np.full((T, Nb), np.nan, np.float32)
    price[row, col] = X_df["sell_price"].to_numpy(np.float32)
    cal = X_df.drop_duplicates("ds").set_index("ds").reindex(panel.time_index)
    state = static.set_index(static["unique_id"].map(nix2node))["state_id"].loc[bottom_ids].to_numpy()
    snap_by_state = {s: cal[f"snap_{s}"].fillna(0).to_numpy(np.float32) for s in np.unique(state)}
    snap = np.stack([snap_by_state[s] for s in state], axis=1)
    panel.covariates = {"sell_price": price, "snap": snap}
    events = pd.DataFrame({f"event_{t}": ((cal["event_type_1"].astype(str) == t)
                                          | (cal["event_type_2"].astype(str) == t)).astype(np.float32)
                           for t in EVENT_TYPES}, index=panel.time_index)

    # 4) temporal-GNN inputs --------------------------------------------------------------------
    cfg = hp.PrepConfig(hierarchy_cols=None, freq="D", missing="zero", val_len=28, test_len=28)
    data = hp.prepare(panel, cfg, u_extra=events, graph="knn", k=k, smooth=smooth, hierarchy=hier)

    if not filters:
        assert data.level_sizes == [1, 3, 10, 30, 70, 30490], data.level_sizes
    print(f"[levels] {list(zip(data.level_names, data.level_sizes))} | HiGP {data.higp_model_kwargs()}")
    for name, (a, b) in data.split.items():
        n_win = len(hp.WindowDataset(data, name, window=window, horizon=horizon))
        print(f"[split] {name:5s}: {data.time_index[a].date()} .. {data.time_index[b - 1].date()} "
              f"({b - a} days) | {n_win} windows (W={window}, H={horizon})")
    print(f"[mask] supervised cells {data.mask.mean():.1%} (rest: before first sale or no price)")
    print(f"[covariates] u {data.u_names} | x {data.x_names}")
    print(f"[graph] {data.edge_index.shape[1]} directed edges over {Nb} series "
          f"(kNN k={k} on {smooth}-day smoothed train sales)")
    data.save(out_dir)
    print(f"[saved] {out_dir}")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out", default="./prepared/m5")
    p.add_argument("--work-dir", default="./data_filtered", help="filtered raw files go here")
    p.add_argument("--states", nargs="*")
    p.add_argument("--stores", nargs="*")
    p.add_argument("--cats", nargs="*")
    p.add_argument("--depts", nargs="*")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--smooth", type=int, default=7)
    p.add_argument("--window", type=int, default=56)
    p.add_argument("--horizon", type=int, default=28)      # M5 forecast horizon
    a = p.parse_args()
    flt = {c: v for c, v in [("state_id", a.states), ("store_id", a.stores),
                             ("cat_id", a.cats), ("dept_id", a.depts)] if v}
    main(a.data_dir, a.out, flt, a.work_dir, a.k, a.smooth, a.window, a.horizon)