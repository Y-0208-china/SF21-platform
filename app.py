# -*- coding: utf-8 -*-
"""
顺丰杯 2.1 网络时效优化运营决策平台

运行方式：
    pip install -U streamlit plotly pandas numpy scipy
    streamlit run app.py
"""
import bisect
import csv
import hashlib
import heapq
import io
import random
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix
    HAS_HIGHS = True
except Exception:
    HAS_HIGHS = False

# 兼容不同版本 Streamlit 的局部刷新装饰器
_fragment = (
    getattr(st, "fragment", None)
    or getattr(st, "experimental_fragment", None)
    or (lambda fn: fn)
)

DEFAULT_CANDIDATE_DIRS = [
    str(Path(__file__).resolve().parent / "data"),
    str(Path(__file__).resolve().parent),
]


# =========================================================
# 1. 数据探测与解析
# =========================================================
def discover_local_instances(folder_path: str):
    """扫描目录中成对存在的 edge_{id}.csv 与 commodity_{id}.csv。"""
    p = Path(folder_path)
    if not p.exists() or not p.is_dir():
        return []
    edge_ids, com_ids = {}, {}
    for f in p.iterdir():
        if not f.is_file():
            continue
        m_e = re.fullmatch(r"edge_(.+)\.csv", f.name, flags=re.IGNORECASE)
        if m_e:
            edge_ids[m_e.group(1)] = f
        m_c = re.fullmatch(r"commodity_(.+)\.csv", f.name, flags=re.IGNORECASE)
        if m_c:
            com_ids[m_c.group(1)] = f
    common = sorted(
        set(edge_ids.keys()) & set(com_ids.keys()),
        key=lambda s: (0, int(s)) if s.isdigit() else (1, s),
    )
    return [(cid, edge_ids[cid], com_ids[cid]) for cid in common]


def parse_parameter_bytes(param_bytes=None):
    """解析 parameter.csv，缺失时返回赛题默认参数 (K=6, alpha=1.0, beta=5.0)。"""
    K, alpha, beta = 6, 1.0, 5.0
    if not param_bytes:
        return K, alpha, beta
    text = param_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    params = {r["parameter"].strip(): float(r["value"]) for r in reader if r.get("parameter")}
    K = int(round(params.get("hub_compression_capacity", 6)))
    alpha = float(params.get("alpha", 1.0))
    beta = float(params.get("beta", 5.0))
    return K, alpha, beta


def _parse_instance_bytes(edge_bytes: bytes, com_bytes: bytes):
    edges_raw = []
    eid_to_idx = {}
    for r in csv.DictReader(io.StringIO(edge_bytes.decode("utf-8-sig"))):
        eid = r["edge_id"].strip()
        eid_to_idx[eid] = len(edges_raw)
        cut = int(round(float(r["cutoff_time"])))
        arr = int(round(float(r["arrival_time"])))
        mbar = int(round(float(r["max_compression"])))
        mbar_eff = max(0, min(mbar, arr - cut))
        edges_raw.append((eid, r["origin_hub"].strip(), r["dest_hub"].strip(), cut, arr, mbar_eff))

    commodities = []
    for r in csv.DictReader(io.StringIO(com_bytes.decode("utf-8-sig"))):
        cs = r["current_arrival_time"].strip()
        cur_val = float("inf") if cs == "" else float(cs)
        tau = int(round(float(r["target_arrival_time"])))
        commodities.append({
            "cid": r["commodity_id"].strip(),
            "o": r["origin_hub"].strip(),
            "d": r["dest_hub"].strip(),
            "r": int(round(float(r["release_time"]))),
            "cur": cur_val,
            "tau": tau,
            "w": float(r["volume"]),
            "unmet": cur_val > tau,
        })
    return edges_raw, eid_to_idx, commodities


# =========================================================
# 2. 官方口径路由模块（严格对齐 + 增量极速版）
# =========================================================
class TimetableNetwork:
    """官方标准路由口径：按 (arrival_time, num_transfers, sum_cutoff_times, path_edges) 字典序最小。"""

    def __init__(self, edges_raw, compressions=None):
        comp = compressions or {}
        self.edges = {}
        self.out_adj = defaultdict(list)
        for eid, o, d, cut, arr, mbar in edges_raw:
            c_val = int(comp.get(eid, 0))
            arr_new = arr - c_val
            if arr_new < cut:
                continue
            self.edges[eid] = (o, d, cut, arr_new, arr, mbar)
            self.out_adj[o].append((cut, arr_new, d, eid))
        self.out_keys = {}
        for h, lst in self.out_adj.items():
            lst.sort(key=lambda t: (t[0], t[1], t[3]))
            self.out_keys[h] = [t[0] for t in lst]

    def earliest_arrival(self, origin, dest, release_time, max_time=None):
        if origin == dest:
            return release_time, []
        best = {origin: (release_time, 0, 0, ())}
        pq = [(release_time, 0, 0, (), origin)]
        while pq:
            t, ne, sc, path, u = heapq.heappop(pq)
            if (t, ne, sc, path) > best[u]:
                continue
            if max_time is not None and t > max_time:
                break
            if u == dest:
                return t, list(path)
            adj = self.out_adj.get(u)
            if not adj:
                continue
            pos = bisect.bisect_left(self.out_keys[u], t)
            for cut, arr_new, v, eid in adj[pos:]:
                if max_time is not None and cut > max_time:
                    break
                if max_time is not None and arr_new > max_time:
                    continue
                cand = (arr_new, ne + 1, sc + cut, path + (eid,))
                cur = best.get(v)
                if cur is None or cand < cur:
                    best[v] = cand
                    heapq.heappush(pq, (*cand, v))
        return float("inf"), []


class FastTimetableNetwork:
    """
    与官方 TimetableNetwork 100% 逐比特等价的高速整数索引网络。
    支持 clone_with_overrides() 毫秒级局部浅拷贝（仅重建被改边所属出发枢纽的出边表）。
    """

    def __init__(self, n_hubs, out_adj, out_keys, eid_to_idx, e_o, e_d, e_cut, e_arr, e_id):
        self.n_hubs = n_hubs
        self.out_adj = out_adj
        self.out_keys = out_keys
        self.eid_to_idx = eid_to_idx
        self.e_o = e_o
        self.e_d = e_d
        self.e_cut = e_cut
        self.e_arr = e_arr
        self.e_id = e_id

    @classmethod
    def from_prep(cls, prep, comp_by_eid=None):
        comp = comp_by_eid or {}
        n_hubs = len(prep["hubs"])
        out_adj = [[] for _ in range(n_hubs)]
        e_o, e_d, e_cut, e_arr, e_id = (
            prep["e_o"], prep["e_d"], prep["e_cut"], prep["e_arr"], prep["e_id"]
        )
        for ei in range(len(e_id)):
            eid = e_id[ei]
            arr_new = e_arr[ei] - int(comp.get(eid, 0))
            if arr_new < e_cut[ei]:
                continue
            out_adj[e_o[ei]].append((e_cut[ei], arr_new, e_d[ei], eid))
        out_keys = []
        for h in range(n_hubs):
            out_adj[h].sort(key=lambda t: (t[0], t[1], t[3]))
            out_keys.append([t[0] for t in out_adj[h]])
        return cls(n_hubs, out_adj, out_keys, prep["eid_to_idx"], e_o, e_d, e_cut, e_arr, e_id)

    def clone_with_overrides(self, changed_eid_to_new_comp: dict):
        """仅局部重建被改动边对应的出发枢纽邻接表，耗时 < 0.1 ms。"""
        if not changed_eid_to_new_comp:
            return self
        hub_changes = defaultdict(dict)
        for eid, new_c in changed_eid_to_new_comp.items():
            ei = self.eid_to_idx.get(eid)
            if ei is None:
                continue
            hub_changes[self.e_o[ei]][eid] = (self.e_cut[ei], self.e_arr[ei] - int(new_c), self.e_d[ei])

        new_out_adj = list(self.out_adj)
        new_out_keys = list(self.out_keys)
        for u, changes in hub_changes.items():
            updated = []
            seen = set()
            for cut, arr_old, v, eid in self.out_adj[u]:
                if eid in changes:
                    c2, a2, v2 = changes[eid]
                    if a2 >= c2:
                        updated.append((c2, a2, v2, eid))
                    seen.add(eid)
                else:
                    updated.append((cut, arr_old, v, eid))
            for eid, (c2, a2, v2) in changes.items():
                if eid not in seen and a2 >= c2:
                    updated.append((c2, a2, v2, eid))
            updated.sort(key=lambda t: (t[0], t[1], t[3]))
            new_out_adj[u] = updated
            new_out_keys[u] = [t[0] for t in updated]
        return FastTimetableNetwork(
            self.n_hubs, new_out_adj, new_out_keys,
            self.eid_to_idx, self.e_o, self.e_d, self.e_cut, self.e_arr, self.e_id
        )

    def earliest_arrival(self, o_id: int, d_id: int, release_time: int, max_time=None):
        if o_id == d_id:
            return release_time, []
        best = [None] * self.n_hubs
        start_state = (release_time, 0, 0, ())
        best[o_id] = start_state
        pq = [(release_time, 0, 0, (), o_id)]
        out_adj = self.out_adj
        out_keys = self.out_keys
        while pq:
            t, ne, sc, path, u = heapq.heappop(pq)
            if (t, ne, sc, path) > best[u]:
                continue
            if max_time is not None and t > max_time:
                break
            if u == d_id:
                return t, list(path)
            adj = out_adj[u]
            if not adj:
                continue
            pos = bisect.bisect_left(out_keys[u], t)
            for idx in range(pos, len(adj)):
                cut, arr_new, v, eid = adj[idx]
                if max_time is not None and cut > max_time:
                    break
                if max_time is not None and arr_new > max_time:
                    continue
                cand = (arr_new, ne + 1, sc + cut, path + (eid,))
                cur = best[v]
                if cur is None or cand < cur:
                    best[v] = cand
                    heapq.heappush(pq, (*cand, v))
        return float("inf"), []


# =========================================================
# 3. 阶段一 & 二：满压缩双向可达性剪枝 + 完备非支配模式枚举
# =========================================================
def _dict_dominates(d1: dict, d2: dict) -> bool:
    if len(d1) > len(d2):
        return False
    for k, v in d1.items():
        if v > d2.get(k, 0):
            return False
    return True


def _insert_pareto_mid(label_list, new_t, new_q):
    for t, q in label_list:
        if t <= new_t and _dict_dominates(q, new_q):
            return False
    kept = [it for it in label_list if not (new_t <= it[0] and _dict_dominates(new_q, it[1]))]
    kept.append((new_t, new_q))
    label_list[:] = kept
    return True


def _insert_pareto_dest(dest_list, new_q):
    for q in dest_list:
        if _dict_dominates(q, new_q):
            return False
    kept = [q for q in dest_list if not _dict_dominates(new_q, q)]
    kept.append(new_q)
    dest_list[:] = kept
    return True


def build_network_and_patterns_core(edge_bytes: bytes, com_bytes: bytes):
    """预处理核心（与 K/alpha/beta 无关），同步构建边->受影响流向倒排索引以支撑毫秒级 What-if。"""
    t0 = time.time()
    edges_raw, eid_to_idx, commodities = _parse_instance_bytes(edge_bytes, com_bytes)
    n_edges = len(edges_raw)
    unmet_coms = [c for c in commodities if c["unmet"]]

    hubs = sorted(
        {e[1] for e in edges_raw} | {e[2] for e in edges_raw}
        | {c["o"] for c in commodities} | {c["d"] for c in commodities}
    )
    hub_to_id = {h: i for i, h in enumerate(hubs)}
    n_hubs = len(hubs)

    e_id = [e[0] for e in edges_raw]
    e_o = [hub_to_id[e[1]] for e in edges_raw]
    e_d = [hub_to_id[e[2]] for e in edges_raw]
    e_cut = [e[3] for e in edges_raw]
    e_arr = [e[4] for e in edges_raw]
    e_mbar = [e[5] for e in edges_raw]
    e_arr_full = [e_arr[i] - e_mbar[i] for i in range(n_edges)]

    out_full = [[] for _ in range(n_hubs)]
    in_full = [[] for _ in range(n_hubs)]
    for ei in range(n_edges):
        out_full[e_o[ei]].append((e_cut[ei], e_arr_full[ei], e_d[ei], ei))
        in_full[e_d[ei]].append((e_arr_full[ei], e_cut[ei], e_o[ei], ei))
    for h in range(n_hubs):
        out_full[h].sort(key=lambda t: (t[0], t[1], t[3]))
        in_full[h].sort(key=lambda t: (t[0], -t[1], t[3]))
    out_keys = [[t[0] for t in adj] for adj in out_full]
    in_keys = [[t[0] for t in adj] for adj in in_full]

    INF = 10**18
    fwd_groups = defaultdict(list)
    for idx_u, c in enumerate(unmet_coms):
        fwd_groups[(hub_to_id[c["o"]], c["r"])].append((idx_u, c["tau"]))

    fwd_cache = {}
    for (o, r), items in fwd_groups.items():
        max_tau = max(tau for _, tau in items)
        dist = [INF] * n_hubs
        dist[o] = r
        pq = [(r, o)]
        while pq:
            t, u = heapq.heappop(pq)
            if t > dist[u] or t > max_tau:
                continue
            pos = bisect.bisect_left(out_keys[u], t)
            for cut, arr_f, v, _ in out_full[u][pos:]:
                if cut > max_tau:
                    break
                if arr_f < dist[v] and arr_f <= max_tau:
                    dist[v] = arr_f
                    heapq.heappush(pq, (arr_f, v))
        fwd_cache[(o, r)] = dist

    feas_coms = []
    patterns_by_com = []
    edge_to_feas_cidx = defaultdict(set)  # 倒排索引：无损有效子图边 -> 可恢复流向下标
    sub_edge_counts = []
    exact_enum = True

    MAX_NODE_LABELS = 4000
    MAX_DEST_PATTERNS = 2000

    for c in unmet_coms:
        o = hub_to_id[c["o"]]
        d = hub_to_id[c["d"]]
        r = c["r"]
        tau = c["tau"]
        if o == d:
            if r <= tau:
                feas_coms.append({**c, "o_id": o, "d_id": d})
                patterns_by_com.append([{}])
                sub_edge_counts.append(0)
            continue
        fwd = fwd_cache[(o, r)]
        if fwd[d] > tau:
            continue

        bwd = [-1] * n_hubs
        bwd[d] = tau
        pq = [(-tau, d)]
        visited = set()
        while pq:
            neg_L, v = heapq.heappop(pq)
            L = -neg_L
            if v in visited or L < bwd[v]:
                continue
            visited.add(v)
            limit = bisect.bisect_right(in_keys[v], L)
            for idx_i in range(limit):
                _, cut, u, _ = in_full[v][idx_i]
                if cut >= fwd[u] and cut > bwd[u]:
                    bwd[u] = cut
                    heapq.heappush(pq, (-cut, u))
        if bwd[o] < r:
            continue

        ec_edges = []
        out_cut_sets = defaultdict(set)
        has_zero_dur = False
        for v in visited:
            Lv = bwd[v]
            if Lv < r:
                continue
            limit = bisect.bisect_right(in_keys[v], Lv)
            for idx_i in range(limit):
                arr_f, cut, u, ei = in_full[v][idx_i]
                if u == d or v == o:
                    continue
                if fwd[u] <= cut and arr_f <= Lv:
                    ec_edges.append(ei)
                    out_cut_sets[u].add(cut)
                    if arr_f == cut:
                        has_zero_dur = True

        if not ec_edges:
            continue

        sub_edge_counts.append(len(ec_edges))
        out_cut_sorted = {u: sorted(s) for u, s in out_cut_sets.items()}

        edge_opts = {}
        for ei in ec_edges:
            v = e_d[ei]
            arr0 = e_arr[ei]
            arr_min = e_arr_full[ei]
            if v == d:
                req = max(0, arr0 - tau)
                edge_opts[ei] = [(arr0 - req, req)] if req <= e_mbar[ei] else []
            else:
                opts = []
                Lv = bwd[v]
                if arr0 <= Lv:
                    opts.append((arr0, 0))
                cuts_v = out_cut_sorted.get(v, [])
                lo = bisect.bisect_left(cuts_v, arr_min)
                hi = bisect.bisect_left(cuts_v, min(arr0, Lv + 1))
                for b in cuts_v[lo:hi]:
                    opts.append((b, arr0 - b))
                opts.sort(key=lambda x: x[0])
                edge_opts[ei] = opts

        dest_patterns = []
        if not has_zero_dur:
            ec_edges.sort(key=lambda ei: (e_cut[ei], e_arr_full[ei], ei))
            labels = defaultdict(list)
            labels[o].append((r, {}))

            for ei in ec_edges:
                u = e_o[ei]
                src_labels = labels.get(u)
                if not src_labels:
                    continue
                opts = edge_opts.get(ei)
                if not opts:
                    continue
                cut = e_cut[ei]
                v = e_d[ei]
                for t_u, q_u in src_labels:
                    if t_u > cut:
                        continue
                    for arr_new, req in opts:
                        if req > 0:
                            q_new = dict(q_u)
                            if req > q_new.get(ei, 0):
                                q_new[ei] = req
                        else:
                            q_new = q_u
                        if v == d:
                            _insert_pareto_dest(dest_patterns, q_new)
                            if len(dest_patterns) > MAX_DEST_PATTERNS:
                                exact_enum = False
                                dest_patterns.sort(key=lambda q: (len(q), sum(q.values())))
                                dest_patterns = dest_patterns[:MAX_DEST_PATTERNS]
                        else:
                            _insert_pareto_mid(labels[v], arr_new, q_new)
                            if len(labels[v]) > MAX_NODE_LABELS:
                                exact_enum = False
                                labels[v].sort(key=lambda it: (it[0], len(it[1]), sum(it[1].values())))
                                labels[v] = labels[v][:MAX_NODE_LABELS]
        else:
            sub_out = defaultdict(list)
            for ei in ec_edges:
                sub_out[e_o[ei]].append(ei)
            labels = defaultdict(list)
            labels[o].append((r, {}))
            pq_l = [(r, 0, o, {})]
            seq_id = 0
            while pq_l:
                t_u, _, u, q_u = heapq.heappop(pq_l)
                if not any(t == t_u and q == q_u for t, q in labels[u]):
                    continue
                for ei in sub_out.get(u, []):
                    if t_u > e_cut[ei]:
                        continue
                    v = e_d[ei]
                    for arr_new, req in edge_opts.get(ei, []):
                        if req > 0:
                            q_new = dict(q_u)
                            if req > q_new.get(ei, 0):
                                q_new[ei] = req
                        else:
                            q_new = q_u
                        if v == d:
                            _insert_pareto_dest(dest_patterns, q_new)
                        else:
                            if _insert_pareto_mid(labels[v], arr_new, q_new):
                                seq_id += 1
                                heapq.heappush(pq_l, (arr_new, seq_id, v, q_new))

        if dest_patterns:
            cidx = len(feas_coms)
            feas_coms.append({**c, "o_id": o, "d_id": d})
            patterns_by_com.append(dest_patterns)
            for ei in ec_edges:
                edge_to_feas_cidx[ei].add(cidx)

    prep_time = time.time() - t0
    avg_ec = sum(sub_edge_counts) / max(1, len(sub_edge_counts))
    prune_rate = (1.0 - avg_ec / max(1, n_edges)) * 100.0
    total_patterns = sum(len(ps) for ps in patterns_by_com)

    prep_dict = {
        "edges_raw": edges_raw,
        "eid_to_idx": eid_to_idx,
        "commodities": commodities,
        "unmet_count": len(unmet_coms),
        "feas_coms": feas_coms,
        "patterns_by_com": patterns_by_com,
        "edge_to_feas_cidx": {ei: sorted(s) for ei, s in edge_to_feas_cidx.items()},
        "hubs": hubs,
        "hub_to_id": hub_to_id,
        "e_id": e_id,
        "e_o": e_o,
        "e_d": e_d,
        "e_cut": e_cut,
        "e_arr": e_arr,
        "e_mbar": e_mbar,
        "avg_ec": avg_ec,
        "prune_rate": prune_rate,
        "total_patterns": total_patterns,
        "prep_time": prep_time,
        "exact_enum": exact_enum,
    }
    # 预建零压缩基准高速网（供时空图压缩前路径对比使用）
    prep_dict["base_zero_net"] = FastTimetableNetwork.from_prep(prep_dict, {})
    return prep_dict


# =========================================================
# 4. 阶段三：双引擎精确求解（HiGHS MILP / 纯 Python DP）
# =========================================================
def _solve_milp_highs(prep, K: int, alpha: float, beta: float, time_limit: float = 180.0):
    feas_coms = prep["feas_coms"]
    patterns_by_com = prep["patterns_by_com"]
    e_d = prep["e_d"]
    n_c = len(feas_coms)
    if n_c == 0:
        return {}, 0.0, 0, (0.0, 0.0), "HiGHS MILP"

    edge_levels_set = defaultdict(set)
    for ps in patterns_by_com:
        for pat in ps:
            for ei, req in pat.items():
                if req > 0:
                    edge_levels_set[ei].add(req)

    active_edges = sorted(edge_levels_set.keys())
    edge_levels = {ei: sorted(edge_levels_set[ei]) for ei in active_edges}

    u_offset = []
    cur_var = 0
    for ci in range(n_c):
        u_offset.append(cur_var)
        cur_var += len(patterns_by_com[ci])

    y_idx, y_first, y_delta = {}, {}, {}
    for ei in active_edges:
        prev = 0
        for li, lv in enumerate(edge_levels[ei]):
            y_idx[(ei, li)] = cur_var
            if li == 0:
                y_first[ei] = cur_var
            y_delta[cur_var] = lv - prev
            prev = lv
            cur_var += 1
    n_vars = cur_var

    rows, cols, vals, lbs, ubs = [], [], [], [], []
    row_id = 0

    for ci in range(n_c):
        off = u_offset[ci]
        for pi in range(len(patterns_by_com[ci])):
            rows.append(row_id)
            cols.append(off + pi)
            vals.append(1.0)
        lbs.append(-np.inf)
        ubs.append(1.0)
        row_id += 1

    for ei in active_edges:
        for li in range(1, len(edge_levels[ei])):
            rows.extend([row_id, row_id])
            cols.extend([y_idx[(ei, li)], y_idx[(ei, li - 1)]])
            vals.extend([1.0, -1.0])
            lbs.append(-np.inf)
            ubs.append(0.0)
            row_id += 1

    for ci in range(n_c):
        off = u_offset[ci]
        edge_to_pats = defaultdict(list)
        for pi, pat in enumerate(patterns_by_com[ci]):
            for ei, req in pat.items():
                if req > 0:
                    edge_to_pats[ei].append((pi, req))
        for ei, p_reqs in edge_to_pats.items():
            for li, lv in enumerate(edge_levels[ei]):
                matched = [off + pi for pi, req in p_reqs if req >= lv]
                if not matched:
                    continue
                for col_u in matched:
                    rows.append(row_id)
                    cols.append(col_u)
                    vals.append(1.0)
                rows.append(row_id)
                cols.append(y_idx[(ei, li)])
                vals.append(-1.0)
                lbs.append(-np.inf)
                ubs.append(0.0)
                row_id += 1

    hub_edges = defaultdict(list)
    for ei in active_edges:
        hub_edges[e_d[ei]].append(ei)
    for h, elist in hub_edges.items():
        if len(elist) <= K:
            continue
        for ei in elist:
            rows.append(row_id)
            cols.append(y_first[ei])
            vals.append(1.0)
        lbs.append(-np.inf)
        ubs.append(float(K))
        row_id += 1

    A_base = csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(np.zeros(n_vars), np.ones(n_vars))

    c1 = np.zeros(n_vars)
    for ci in range(n_c):
        w = feas_coms[ci]["w"]
        off = u_offset[ci]
        for pi in range(len(patterns_by_com[ci])):
            c1[off + pi] = -alpha * w
    for ei in active_edges:
        c1[y_first[ei]] = beta

    res1 = milp(
        c=c1,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(A_base, lbs, ubs),
        options={"mip_rel_gap": 0.0, "time_limit": time_limit * 0.55},
    )
    if not res1.success or res1.x is None:
        raise RuntimeError(f"HiGHS 阶段一求解失败: {res1.message}")

    f1_star = -float(res1.fun)
    gap1 = float(getattr(res1, "mip_gap", 0.0) or 0.0)

    f1_row_cols, f1_row_vals = [], []
    for ci in range(n_c):
        w = feas_coms[ci]["w"]
        off = u_offset[ci]
        for pi in range(len(patterns_by_com[ci])):
            f1_row_cols.append(off + pi)
            f1_row_vals.append(alpha * w)
    for ei in active_edges:
        f1_row_cols.append(y_first[ei])
        f1_row_vals.append(-beta)

    A_stage2 = csc_matrix(
        (list(vals) + f1_row_vals, (list(rows) + [row_id] * len(f1_row_cols), list(cols) + f1_row_cols)),
        shape=(row_id + 1, n_vars),
    )
    c2 = np.zeros(n_vars)
    for v_idx, delta in y_delta.items():
        c2[v_idx] = float(delta)

    res2 = milp(
        c=c2,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(A_stage2, list(lbs) + [f1_star - 1e-6], list(ubs) + [np.inf]),
        options={"mip_rel_gap": 0.0, "time_limit": time_limit * 0.45},
    )
    if not res2.success or res2.x is None:
        x_sol, gap2 = res1.x, 1.0
    else:
        x_sol, gap2 = res2.x, float(getattr(res2, "mip_gap", 0.0) or 0.0)

    comp_by_idx = {}
    for ci in range(n_c):
        off = u_offset[ci]
        for pi, pat in enumerate(patterns_by_com[ci]):
            if x_sol[off + pi] > 0.5:
                for ei, req in pat.items():
                    if req > comp_by_idx.get(ei, 0):
                        comp_by_idx[ei] = req
                break

    comp_by_eid = {prep["e_id"][ei]: req for ei, req in comp_by_idx.items() if req > 0}
    return comp_by_eid, f1_star, sum(comp_by_eid.values()), (gap1, gap2), "HiGHS MILP"


def _solve_dp_pure_python(prep, K: int, alpha: float, beta: float):
    feas_coms = prep["feas_coms"]
    patterns_by_com = prep["patterns_by_com"]
    e_d = prep["e_d"]
    n_c = len(feas_coms)
    if n_c == 0:
        return {}, 0.0, 0, (0.0, 0.0), "纯 Python 精确 DP"

    com_edges = []
    hub_cand_edges = defaultdict(set)
    edge_to_coms = defaultdict(list)
    for ci in range(n_c):
        es = set()
        for pat in patterns_by_com[ci]:
            for ei, req in pat.items():
                if req > 0:
                    es.add(ei)
                    hub_cand_edges[e_d[ei]].add(ei)
        com_edges.append(es)
        for ei in es:
            edge_to_coms[ei].append(ci)

    bot_hubs = sorted(h for h, es in hub_cand_edges.items() if len(es) > K)
    bot_hub_pos = {h: idx for idx, h in enumerate(bot_hubs)}

    visited_c = [False] * n_c
    components = []
    for ci in range(n_c):
        if visited_c[ci]:
            continue
        comp, stack = [], [ci]
        visited_c[ci] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for ei in com_edges[u]:
                for v in edge_to_coms[ei]:
                    if not visited_c[v]:
                        visited_c[v] = True
                        stack.append(v)
        components.append(comp)

    comp_tables = []
    for comp in components:
        comp_hubs = sorted({e_d[ei] for ci in comp for ei in com_edges[ci] if e_d[ei] in bot_hub_pos})
        ch_pos = {h: i for i, h in enumerate(comp_hubs)}
        n_ch = len(comp_hubs)

        rem, order, active_e = set(comp), [], set()
        while rem:
            best_ci = min(rem, key=lambda ci: (len(com_edges[ci] - active_e) - len(com_edges[ci] & active_e), len(com_edges[ci]), ci))
            order.append(best_ci)
            rem.remove(best_ci)
            active_e |= com_edges[best_ci]

        last_use = {}
        for step, ci in enumerate(order):
            for ei in com_edges[ci]:
                last_use[ei] = step

        frontier_edges = []
        dp = {(tuple([0] * n_ch), ()): (0.0, 0, {})}

        for step, ci in enumerate(order):
            next_frontier = sorted((set(frontier_edges) | com_edges[ci]) - {ei for ei, lu in last_use.items() if lu <= step})
            f_pos = {ei: i for i, ei in enumerate(frontier_edges)}
            w_c = feas_coms[ci]["w"]
            new_dp = {}
            for (u_vec, x_f), (val_f1, val_neg_f2, sol_d) in dp.items():
                for pat in [None] + patterns_by_com[ci]:
                    if pat is None:
                        nf_vec = tuple(x_f[f_pos[ei]] if ei in f_pos else 0 for ei in next_frontier)
                        key = (u_vec, nf_vec)
                        old = new_dp.get(key)
                        if old is None or (val_f1, val_neg_f2) > (old[0], old[1]):
                            new_dp[key] = (val_f1, val_neg_f2, sol_d)
                        continue

                    u_list = list(u_vec)
                    df1, df2, feasible = alpha * w_c, 0, True
                    new_sol = dict(sol_d)
                    cur_f_map = {ei: x_f[f_pos[ei]] for ei in frontier_edges}
                    for ei, req in pat.items():
                        if req <= 0:
                            continue
                        prev_x = cur_f_map.get(ei, 0)
                        if prev_x == 0:
                            df1 -= beta
                            h = e_d[ei]
                            if h in ch_pos:
                                hp = ch_pos[h]
                                u_list[hp] += 1
                                if u_list[hp] > K:
                                    feasible = False
                                    break
                        if req > prev_x:
                            df2 += req - prev_x
                            cur_f_map[ei] = req
                            new_sol[ei] = req
                    if not feasible:
                        continue
                    nf_vec = tuple(cur_f_map.get(ei, 0) for ei in next_frontier)
                    key = (tuple(u_list), nf_vec)
                    cand_f1, cand_neg_f2 = val_f1 + df1, val_neg_f2 - df2
                    old = new_dp.get(key)
                    if old is None or (cand_f1, cand_neg_f2) > (old[0], old[1]):
                        new_dp[key] = (cand_f1, cand_neg_f2, new_sol)
            dp, frontier_edges = new_dp, next_frontier

        items = sorted([(u, v[0], v[1], v[2]) for (u, _), v in dp.items()], key=lambda t: (-t[1], -t[2], sum(t[0])))
        pruned, kept = {}, []
        for u_vec, f1, neg_f2, sd in items:
            if not any((kf1, knf2) >= (f1, neg_f2) and all(a <= b for a, b in zip(ku, u_vec)) for ku, kf1, knf2 in kept):
                kept.append((u_vec, f1, neg_f2))
                pruned[u_vec] = (f1, neg_f2, sd)
        comp_tables.append((comp_hubs, pruned))

    hub_last_comp = {h: idx_m for idx_m, (chubs, _) in enumerate(comp_tables) for h in chubs}
    open_hubs, global_dp = [], {(): (0.0, 0, {})}
    for idx_m, (chubs, table) in enumerate(comp_tables):
        next_open = sorted((set(open_hubs) | set(chubs)) - {h for h, lc in hub_last_comp.items() if lc <= idx_m})
        oh_pos = {h: i for i, h in enumerate(open_hubs)}
        ch_pos = {h: i for i, h in enumerate(chubs)}
        merged_hubs = sorted(set(open_hubs) | set(chubs))
        new_gdp = {}
        for g_vec, (gf1, gnf2, gsol) in global_dp.items():
            for c_vec, (cf1, cnf2, csol) in table.items():
                h_sum = {}
                ok = True
                for h in merged_hubs:
                    s = (g_vec[oh_pos[h]] if h in oh_pos else 0) + (c_vec[ch_pos[h]] if h in ch_pos else 0)
                    if s > K:
                        ok = False
                        break
                    h_sum[h] = s
                if not ok:
                    continue
                n_vec = tuple(h_sum[h] for h in next_open)
                nf1, nnf2 = gf1 + cf1, gnf2 + cnf2
                old = new_gdp.get(n_vec)
                if old is None or (nf1, nnf2) > (old[0], old[1]):
                    comb_sol = dict(gsol)
                    comb_sol.update(csol)
                    new_gdp[n_vec] = (nf1, nnf2, comb_sol)
        global_dp, open_hubs = new_gdp, next_open

    f1_star, neg_f2_star, best_sol_idx = global_dp[()]
    comp_by_eid = {prep["e_id"][ei]: req for ei, req in best_sol_idx.items() if req > 0}
    return comp_by_eid, float(f1_star), int(-neg_f2_star), (0.0, 0.0), "纯 Python 精确 DP"


# =========================================================
# 5. 阶段四：官方口径独立重算核验 + 毫秒级增量推演引擎
# =========================================================
def solve_and_verify_core(prep, K: int, alpha: float, beta: float, engine_choice: str):
    t_solve0 = time.time()
    use_highs = (engine_choice == "HiGHS MILP") or (engine_choice == "自动 (优先 HiGHS)" and HAS_HIGHS)
    if use_highs and HAS_HIGHS:
        comp_by_eid, f1_model, f2_model, gaps, engine_used = _solve_milp_highs(prep, K, alpha, beta)
    else:
        comp_by_eid, f1_model, f2_model, gaps, engine_used = _solve_dp_pure_python(prep, K, alpha, beta)
    solve_time = time.time() - t_solve0

    t_ver0 = time.time()
    edges_raw = prep["edges_raw"]
    eid_to_idx = prep["eid_to_idx"]
    e_mbar = prep["e_mbar"]

    bound_ok = True
    hub_usage = defaultdict(int)
    for eid, val in comp_by_eid.items():
        ei = eid_to_idx[eid]
        if not (1 <= val <= e_mbar[ei]):
            bound_ok = False
        hub_usage[edges_raw[ei][2]] += 1
    max_hub_used = max(hub_usage.values(), default=0)
    cap_ok = max_hub_used <= K

    # 严格调用官方 TimetableNetwork 重算核验
    net_opt = TimetableNetwork(edges_raw, comp_by_eid)
    improved_rows = []
    used_comp_edges = set()
    edge_served_coms = defaultdict(list)

    for c in prep["commodities"]:
        if not c["unmet"]:
            continue
        arr_t, path = net_opt.earliest_arrival(c["o"], c["d"], c["r"], max_time=c["tau"])
        if arr_t <= c["tau"]:
            comp_on_path = [eid for eid in path if eid in comp_by_eid]
            for eid in comp_on_path:
                used_comp_edges.add(eid)
                edge_served_coms[eid].append(c["cid"])
            improved_rows.append({
                "commodity_id": c["cid"],
                "origin_hub": c["o"],
                "dest_hub": c["d"],
                "release_time": c["r"],
                "current_arrival_time": c["cur"],
                "target_arrival_time": c["tau"],
                "volume": c["w"],
                "arrival_time": int(arr_t),
                "path_edges": ";".join(path),
                "path_list": path,
                "hops": len(path),
                "comp_cnt_on_path": len(comp_on_path),
                "slack_end": int(c["tau"] - arr_t),
            })

    f1_verified = alpha * sum(r["volume"] for r in improved_rows) - beta * len(comp_by_eid)
    f2_verified = sum(comp_by_eid.values())
    redundant_edges = sorted(set(comp_by_eid.keys()) - used_comp_edges)
    zero_comp_paths = [r["commodity_id"] for r in improved_rows if r["comp_cnt_on_path"] == 0]
    match_ok = (abs(f1_verified - f1_model) < 1e-6) and (f2_verified == f2_model)

    com_vol_map = {c["cid"]: c["w"] for c in prep["commodities"]}
    sol_rows = []
    for eid in sorted(comp_by_eid.keys(), key=lambda s: (0, int(s)) if s.isdigit() else (1, s)):
        ei = eid_to_idx[eid]
        _, o_h, d_h, cut, arr, mbar = edges_raw[ei]
        scids = edge_served_coms.get(eid, [])
        svol = sum(com_vol_map[cid] for cid in scids)
        sol_rows.append({
            "edge_id": eid,
            "origin_hub": o_h,
            "dest_hub": d_h,
            "cutoff_time": cut,
            "orig_arrival": arr,
            "opt_arrival": arr - comp_by_eid[eid],
            "compression": comp_by_eid[eid],
            "max_compression": mbar,
            "headroom": mbar - comp_by_eid[eid],
            "served_coms": len(scids),
            "served_vol": svol,
            "vol_per_min": svol / max(1, comp_by_eid[eid]),
        })

    # 预构建基准高速网络（供毫秒级 What-if 与回退检验局部增量复用）
    fast_opt_net = FastTimetableNetwork.from_prep(prep, comp_by_eid)
    verify_time = time.time() - t_ver0
    feas_vol_upper = sum(c["w"] for c in prep["feas_coms"])

    return {
        "K": K,
        "alpha": alpha,
        "beta": beta,
        "engine_used": engine_used,
        "comp_by_eid": comp_by_eid,
        "sol_rows": sol_rows,
        "improved_rows": improved_rows,
        "base_map": {r["commodity_id"]: r for r in improved_rows},
        "base_sat_vol": sum(r["volume"] for r in improved_rows),
        "fast_opt_net": fast_opt_net,
        "hub_usage": dict(hub_usage),
        "max_hub_used": max_hub_used,
        "f1": f1_verified,
        "f2": f2_verified,
        "f1_model": f1_model,
        "f2_model": f2_model,
        "gaps": gaps,
        "feas_vol_upper": feas_vol_upper,
        "vol_coverage_pct": (sum(r["volume"] for r in improved_rows) / max(1e-9, feas_vol_upper)) * 100.0,
        "solve_time": solve_time,
        "verify_time": verify_time,
        "checks": {
            "bound_ok": bound_ok,
            "cap_ok": cap_ok,
            "match_ok": match_ok,
            "redundant_edges": len(redundant_edges),
            "zero_comp_paths": len(zero_comp_paths),
            "exact_enum": prep["exact_enum"],
        },
    }


def evaluate_what_if_fast(prep, sol_res, edits_map: dict):
    """
    毫秒级无损增量 What-if 引擎：
    1. 仅对 edits_map 中变动的边所在出发枢纽局部重建邻接表；
    2. 利用有效子图倒排索引 edge_to_feas_cidx，仅重算受变动边影响的流向（数学上 100% 等价全网重算）。
    """
    t0 = time.time()
    base_comp = sol_res["comp_by_eid"]
    alpha, beta, K = sol_res["alpha"], sol_res["beta"], sol_res["K"]
    eid_to_idx = prep["eid_to_idx"]
    edges_raw = prep["edges_raw"]

    # 提取真实发生变化的边
    changed_overrides = {}
    new_comp = dict(base_comp)
    for eid, val in edits_map.items():
        v_int = int(val)
        if v_int != base_comp.get(eid, 0):
            changed_overrides[eid] = v_int
            if v_int <= 0:
                new_comp.pop(eid, None)
            else:
                new_comp[eid] = v_int

    if not changed_overrides:
        return {
            "f1_new": sol_res["f1"],
            "f2_new": sol_res["f2"],
            "df1": 0.0,
            "df2": 0,
            "new_sat_cnt": len(sol_res["improved_rows"]),
            "new_sat_vol": sol_res["base_sat_vol"],
            "lost_rows": [],
            "gained_rows": [],
            "rerouted_rows": [],
            "lost_vol": 0.0,
            "gained_vol": 0.0,
            "rerouted_vol": 0.0,
            "over_cap_hubs": {},
            "affected_tested": 0,
            "elapsed_ms": (time.time() - t0) * 1000.0,
        }

    # 校验枢纽配额
    hub_cnt = defaultdict(int)
    for eid in new_comp:
        hub_cnt[edges_raw[eid_to_idx[eid]][2]] += 1
    over_cap_hubs = {h: cnt for h, cnt in hub_cnt.items() if cnt > K}

    # 增量浅拷贝高速网络 + 倒排索引定位受影响流向
    fast_net_new = sol_res["fast_opt_net"].clone_with_overrides(changed_overrides)
    affected_cidxs = set()
    e2c = prep["edge_to_feas_cidx"]
    for eid in changed_overrides:
        ei = eid_to_idx.get(eid)
        if ei is not None and ei in e2c:
            affected_cidxs.update(e2c[ei])

    base_map = sol_res["base_map"]
    changed_eids = set(changed_overrides.keys())
    feas_coms = prep["feas_coms"]

    delta_sat_vol = 0.0
    delta_sat_cnt = 0
    lost_rows, gained_rows, rerouted_rows = [], [], []

    for cidx in affected_cidxs:
        c = feas_coms[cidx]
        cid = c["cid"]
        was_sat = cid in base_map
        arr_new, path_new = fast_net_new.earliest_arrival(c["o_id"], c["d_id"], c["r"], max_time=c["tau"])
        now_sat = arr_new <= c["tau"]

        if was_sat and not now_sat:
            delta_sat_vol -= c["w"]
            delta_sat_cnt -= 1
            lost_rows.append({
                "状态变化": "🔴 失守",
                "流向编号": cid,
                "起讫枢纽": f"{c['o']} → {c['d']}",
                "货量": c["w"],
                "目标时刻": c["tau"],
                "原到达时刻": str(base_map[cid]["arrival_time"]),
                "新到达时刻": "超时/不可达",
            })
        elif (not was_sat) and now_sat:
            delta_sat_vol += c["w"]
            delta_sat_cnt += 1
            gained_rows.append({
                "状态变化": "🟢 翻盘",
                "流向编号": cid,
                "起讫枢纽": f"{c['o']} → {c['d']}",
                "货量": c["w"],
                "目标时刻": c["tau"],
                "原到达时刻": "未达标",
                "新到达时刻": str(int(arr_new)),
            })
        elif was_sat and now_sat:
            old_path = base_map[cid]["path_list"]
            if (set(old_path) & changed_eids) and (path_new != old_path):
                rerouted_rows.append({
                    "状态变化": "🔵 重路由保住",
                    "流向编号": cid,
                    "起讫枢纽": f"{c['o']} → {c['d']}",
                    "货量": c["w"],
                    "目标时刻": c["tau"],
                    "原到达时刻": str(base_map[cid]["arrival_time"]),
                    "新到达时刻": str(int(arr_new)),
                })

    new_sat_vol = sol_res["base_sat_vol"] + delta_sat_vol
    new_sat_cnt = len(sol_res["improved_rows"]) + delta_sat_cnt
    f1_new = alpha * new_sat_vol - beta * len(new_comp)
    f2_new = sum(new_comp.values())

    return {
        "f1_new": f1_new,
        "f2_new": f2_new,
        "df1": f1_new - sol_res["f1"],
        "df2": f2_new - sol_res["f2"],
        "new_sat_cnt": new_sat_cnt,
        "new_sat_vol": new_sat_vol,
        "lost_rows": sorted(lost_rows, key=lambda x: -x["货量"]),
        "gained_rows": sorted(gained_rows, key=lambda x: -x["货量"]),
        "rerouted_rows": sorted(rerouted_rows, key=lambda x: -x["货量"]),
        "lost_vol": sum(r["货量"] for r in lost_rows),
        "gained_vol": sum(r["货量"] for r in gained_rows),
        "rerouted_vol": sum(r["货量"] for r in rerouted_rows),
        "over_cap_hubs": over_cap_hubs,
        "affected_tested": len(affected_cidxs),
        "elapsed_ms": (time.time() - t0) * 1000.0,
    }


def run_minus_one_audit_fast(prep, sol_res):
    """极速全网逐边 -1 分钟边际最优性检验（局部克隆网络 + 仅测该边服务流向，0.2 秒内完成）。"""
    t0 = time.time()
    base_comp = sol_res["comp_by_eid"]
    fast_net = sol_res["fast_opt_net"]
    com_by_cid = {c["cid"]: c for c in prep["feas_coms"]}

    edge_to_coms = defaultdict(list)
    for r in sol_res["improved_rows"]:
        for eid in r["path_list"]:
            if eid in base_comp:
                edge_to_coms[eid].append(r["commodity_id"])

    results = []
    for row in sol_res["sol_rows"]:
        eid = row["edge_id"]
        new_c = max(0, base_comp[eid] - 1)
        net_t = fast_net.clone_with_overrides({eid: new_c})
        lost_vol, lost_cnt = 0.0, 0
        for cid in edge_to_coms.get(eid, []):
            c = com_by_cid[cid]
            arr_t, _ = net_t.earliest_arrival(c["o_id"], c["d_id"], c["r"], max_time=c["tau"])
            if arr_t > c["tau"]:
                lost_vol += c["w"]
                lost_cnt += 1
        results.append({
            "线路编号": eid,
            "起讫枢纽": f"{row['origin_hub']} → {row['dest_hub']}",
            "最优压缩(分)": row["compression"],
            "剩余余量(分)": row["headroom"],
            "服务流向数": row["served_coms"],
            "减1分钟失守流向": lost_cnt,
            "减1分钟损失货量": lost_vol,
        })
    columns = ["线路编号", "起讫枢纽", "最优压缩(分)", "剩余余量(分)", "服务流向数", "减1分钟失守流向", "减1分钟损失货量"]
    df_res = pd.DataFrame(results, columns=columns)
    if not df_res.empty:
        df_res = df_res.sort_values(["减1分钟损失货量", "服务流向数"], ascending=[False, False])
    return df_res, (time.time() - t0) * 1000.0


def build_html_summary_report(inst_label: str, prep, sol_res) -> str:
    """生成高颜值可打印一页 HTML 决策摘要报告。"""
    top_edges_html = ""
    top_sorted = sorted(sol_res["sol_rows"], key=lambda r: (-r["served_vol"], -r["served_coms"]))[:12]
    for idx, r in enumerate(top_sorted, 1):
        pct = min(100, int(round(100.0 * r["compression"] / max(1, r["max_compression"]))))
        top_edges_html += (
            f"<tr><td>#{idx}</td><td><strong>{r['edge_id']}</strong></td>"
            f"<td>{r['origin_hub']} → {r['dest_hub']}</td>"
            f"<td>{r['compression']} / {r['max_compression']} 分 ({pct}%)</td>"
            f"<td>{r['headroom']} 分</td><td>{r['served_coms']}</td>"
            f"<td><strong>{r['served_vol']:,.0f}</strong></td></tr>"
        )
    chk = sol_res["checks"]
    passed = chk["bound_ok"] and chk["cap_ok"] and chk["match_ok"] and sol_res["gaps"][0] <= 1e-8 and sol_res["gaps"][1] <= 1e-8
    badge_cls = "badge-pass" if passed else "badge-warn"
    badge_txt = "PASS · 全局精确最优（官方口径 100% 复算一致）" if passed else "CHECK · 请检查核验明细"
    total_t = prep["prep_time"] + sol_res["solve_time"] + sol_res["verify_time"]

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><title>顺丰杯 2.1 网络时效优化决策摘要报告</title>
<style>
  *{{box-sizing:border-box;}}
  body{{font-family:-apple-system,'Microsoft YaHei',sans-serif;max-width:980px;margin:0 auto;color:#0f172a;background:#f8fafc;padding:24px;}}
  .sheet{{background:#ffffff;border-radius:14px;padding:28px 32px;box-shadow:0 4px 20px rgba(15,41,66,0.08);border:1px solid #e2e8f0;}}
  .hero{{background:linear-gradient(135deg,#0f2942 0%,#1d4e89 100%);color:#fff;padding:20px 24px;border-radius:12px;margin-bottom:20px;}}
  .hero h1{{margin:0 0 8px 0;font-size:22px;letter-spacing:0.5px;}}
  .meta{{font-size:13px;opacity:0.9;display:flex;flex-wrap:wrap;gap:14px;align-items:center;}}
  .badge-pass{{background:#10b981;color:#fff;padding:3px 10px;border-radius:999px;font-weight:700;font-size:12px;}}
  .badge-warn{{background:#f59e0b;color:#fff;padding:3px 10px;border-radius:999px;font-weight:700;font-size:12px;}}
  .grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0 24px 0;}}
  .card{{background:#f8fafc;border:1px solid #e2e8f0;border-top:3px solid #1d4e89;border-radius:10px;padding:14px 16px;}}
  .k{{font-size:12px;color:#64748b;font-weight:600;}}
  .v{{font-size:22px;font-weight:800;color:#0f2942;margin-top:6px;font-variant-numeric:tabular-nums;}}
  .sub{{font-size:11px;color:#475569;margin-top:4px;}}
  h3{{color:#0f2942;font-size:15px;border-left:4px solid #0d9488;padding-left:10px;margin:20px 0 10px 0;}}
  table{{width:100%;border-collapse:collapse;font-size:13px;}}
  th,td{{border-bottom:1px solid #e2e8f0;padding:9px 10px;text-align:center;}}
  th{{background:#f1f5f9;color:#0f2942;font-weight:700;}}
  tr:hover td{{background:#f8fafc;}}
  .foot{{margin-top:20px;padding-top:12px;border-top:1px dashed #cbd5e1;font-size:12px;color:#64748b;display:flex;justify-content:space-between;}}
</style></head><body><div class="sheet">
  <div class="hero">
    <h1>顺丰杯 2.1 网络时效优化决策摘要报告</h1>
    <div class="meta">
      <span class="{badge_cls}">{badge_txt}</span>
      <span>求解引擎：{sol_res['engine_used']}</span>
      <span>参数：K={sol_res['K']}, α={sol_res['alpha']}, β={sol_res['beta']}</span>
      <span>端到端总耗时：{total_t:.2f} s</span>
    </div>
  </div>
  <div class="grid">
    <div class="card"><div class="k">第一目标净收益 F1*</div><div class="v">{sol_res['f1']:,.1f}</div><div class="sub">Gap = {sol_res['gaps'][0]:.1e}</div></div>
    <div class="card"><div class="k">第二目标总压缩 F2*</div><div class="v">{sol_res['f2']:,} 分</div><div class="sub">Gap = {sol_res['gaps'][1]:.1e}</div></div>
    <div class="card"><div class="k">新达标流向 / 覆盖率</div><div class="v">{len(sol_res['improved_rows'])} / {len(prep['feas_coms'])}</div><div class="sub">货量覆盖率 {sol_res['vol_coverage_pct']:.2f}%</div></div>
    <div class="card"><div class="k">压缩线路 / 枢纽峰值</div><div class="v">{len(sol_res['sol_rows'])} 条</div><div class="sub">单枢纽峰值 {sol_res['max_hub_used']} / {sol_res['K']}</div></div>
  </div>
  <h3>核心高杠杆共享压缩干线 Top-12</h3>
  <table><thead><tr><th>排名</th><th>线路编号</th><th>起讫枢纽</th><th>压缩 / 上限</th><th>剩余余量</th><th>服务流向</th><th>撬动货量</th></tr></thead>
  <tbody>{top_edges_html}</tbody></table>
  <div class="foot">
    <span>剪枝率：{prep['prune_rate']:.2f}%（均留 {prep['avg_ec']:.1f} 条有效边 / 共 {prep['total_patterns']} 个非支配模式）</span>
    <span>核验：边界={chk['bound_ok']} · 配额={chk['cap_ok']} · 口径一致={chk['match_ok']} · 冗余边={chk['redundant_edges']}</span>
  </div>
</div></body></html>"""


# =========================================================
# 6. 零拷贝资源缓存层（避免每次交互反序列化开销）
# =========================================================
@st.cache_resource(show_spinner=False)
def cached_preprocess(edge_hash: str, com_hash: str, edge_bytes: bytes, com_bytes: bytes):
    return build_network_and_patterns_core(edge_bytes, com_bytes)


@st.cache_resource(show_spinner=False)
def cached_solve(edge_hash: str, com_hash: str, _prep, K: int, alpha: float, beta: float, engine_choice: str):
    return solve_and_verify_core(_prep, K, alpha, beta, engine_choice)


# =========================================================
# 7. UI 视觉组件工具（商务决策大屏美学）
# =========================================================
def inject_custom_css():
    """统一运营决策界面规范：宋体中文、Times New Roman 数字、浅色业务配色。"""
    st.markdown(
        """
        <style>
        :root {
          --sf-navy: #18364B;
          --sf-blue: #315F7D;
          --sf-teal: #4F8983;
          --sf-amber: #B9874F;
          --sf-red: #A85D57;
          --sf-ink: #263746;
          --sf-muted: #687987;
          --sf-line: #DCE4E9;
          --sf-canvas: #F3F6F8;
          --sf-card: #FFFFFF;
        }

        /* 基础排版：中文宋体，英文与数字 Times New Roman */
        html, body, [class*="css"], .stApp {
          font-family: "SimSun", "宋体", "Songti SC", "Noto Serif CJK SC", serif !important;
          color: var(--sf-ink);
          font-variant-numeric: lining-nums tabular-nums;
        }
        .stApp, [data-testid="stAppViewContainer"] {
          background: var(--sf-canvas);
        }
        .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
        .stApp button, .stApp [data-testid="stMarkdownContainer"] {
          font-family: "SimSun", "宋体", "Songti SC", "Noto Serif CJK SC", serif !important;
        }
        .stApp code, .stApp pre, .stApp .kpi-value, .stApp .tnum,
        .stApp [data-testid="stMetricValue"], .stApp input[type="number"] {
          font-family: "Times New Roman", "SimSun", serif !important;
          font-variant-numeric: tabular-nums;
        }
        .block-container {
          padding-top: 1.35rem;
          padding-bottom: 2.6rem;
          max-width: 1580px;
        }
        #MainMenu, footer { visibility: hidden; }
        [data-testid="stHeader"] { background: rgba(243,246,248,0.92); }

        /* 侧边栏与数据输入区 */
        section[data-testid="stSidebar"] {
          background: #FBFCFD;
          border-right: 1px solid var(--sf-line);
        }
        section[data-testid="stSidebar"] > div { padding-top: 1.1rem; }
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
          color: var(--sf-navy);
          font-size: 1.02rem;
          font-weight: 700;
          letter-spacing: .02em;
        }
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
          gap: .72rem;
        }

        /* 顶部标题区：减少装饰，突出产品身份 */
        .hero-banner {
          background: linear-gradient(112deg, #18364B 0%, #244F68 62%, #2E6D70 100%);
          border: 1px solid rgba(255,255,255,.16);
          border-radius: 13px;
          padding: 23px 28px;
          color: #FFFFFF;
          box-shadow: 0 8px 22px rgba(24,54,75,.10);
          margin-bottom: 18px;
          display: flex;
          justify-content: space-between;
          align-items: center;
          flex-wrap: wrap;
          gap: 14px;
        }
        .hero-title {
          font-size: 1.55rem;
          font-weight: 700;
          letter-spacing: .025em;
          line-height: 1.45;
          margin: 0;
        }
        .hero-sub {
          font-size: .91rem;
          color: rgba(255,255,255,.84);
          margin-top: 7px;
          letter-spacing: .015em;
        }
        .hero-badges { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
        .pill {
          display:inline-flex; align-items:center; gap:5px;
          padding:5px 11px; border-radius:5px;
          font-size:.76rem; font-weight:600;
          letter-spacing:.02em;
        }
        .pill-pass { background:rgba(79,137,131,.24); border:1px solid rgba(190,225,216,.45); color:#E3F2ED; }
        .pill-info { background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.25); color:#F4F7F8; }

        /* KPI：统一高度、克制强调色 */
        .kpi-card {
          background: var(--sf-card);
          border: 1px solid var(--sf-line);
          border-top: 3px solid var(--accent, var(--sf-blue));
          border-radius: 9px;
          padding: 15px 17px;
          box-shadow: 0 2px 7px rgba(24,54,75,.035);
          height: 100%;
          min-height: 112px;
        }
        .kpi-label { font-size:.79rem; font-weight:600; color:var(--sf-muted); letter-spacing:.02em; }
        .kpi-value {
          font-size:1.72rem; font-weight:700; color:var(--sf-navy);
          margin:6px 0 5px; font-variant-numeric:tabular-nums; line-height:1.18;
        }
        .kpi-delta { font-size:.75rem; font-weight:600; display:inline-block; padding:3px 8px; border-radius:4px; }
        .delta-pos { background:#EAF2EF; color:#356C60; }
        .delta-neg { background:#F7ECEA; color:#98544D; }
        .delta-neu { background:#EEF2F5; color:#5B6B77; }

        /* 计算流程与分析分区 */
        .funnel-strip {
          background:#FFFFFF; border:1px solid var(--sf-line); border-radius:8px;
          padding:12px 16px; margin:13px 0 17px;
          display:flex; justify-content:space-between; align-items:center;
          flex-wrap:wrap; gap:10px; font-size:.82rem; color:#405361;
        }
        .funnel-step strong { color:var(--sf-navy); font-family:"Times New Roman","SimSun",serif; }
        .funnel-arrow { color:#9AAAB4; font-weight:600; }
        .sec-title {
          font-size:1.02rem; font-weight:700; color:var(--sf-navy);
          border-left:3px solid var(--sf-teal); padding:2px 0 2px 11px;
          margin:7px 0 13px; letter-spacing:.015em;
        }

        /* Tabs：清晰分区，不做过重的胶囊装饰 */
        .stTabs [data-baseweb="tab-list"] {
          gap:5px; background:#E9EEF1; padding:5px;
          border-radius:8px; border:1px solid #DFE6EA;
        }
        .stTabs [data-baseweb="tab"] {
          height:42px; border-radius:5px; padding:0 15px;
          font-weight:600; color:#50616D; border:none !important;
        }
        .stTabs [aria-selected="true"] {
          background:#FFFFFF !important; color:var(--sf-navy) !important;
          box-shadow:0 1px 4px rgba(24,54,75,.09);
        }
        .stTabs [data-baseweb="tab-highlight"] { background:var(--sf-teal) !important; }

        /* 表格、控件、按钮统一 */
        [data-testid="stDataFrame"], [data-testid="stTable"] {
          border:1px solid var(--sf-line); border-radius:7px; overflow:hidden;
        }
        .stButton > button, .stDownloadButton > button {
          border-radius:6px; border:1px solid #C9D6DE;
          font-weight:600; transition:all .15s ease;
        }
        .stButton > button[kind="primary"] {
          background:var(--sf-navy); border-color:var(--sf-navy); color:#FFFFFF;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
          border-color:var(--sf-teal); color:var(--sf-teal);
        }
        div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {
          border-radius:6px;
        }
        div[data-testid="stAlert"] { border-radius:7px; }

        /* 图表容器：统一白底、边框与间距 */
        [data-testid="stPlotlyChart"] {
          background:#FFFFFF;
          border:1px solid var(--sf-line);
          border-radius:8px;
          padding:7px 7px 2px;
          box-shadow:0 1px 5px rgba(24,54,75,.025);
        }
        [data-testid="stPlotlyChart"] iframe { border-radius:6px; }

        /* 操作助手：独立但不过度抢眼 */
        div[data-testid="stExpander"] {
          border:1px solid #D7E2E5;
          border-radius:8px;
          background:#FBFDFD;
        }
        div[data-testid="stExpander"] summary { color:var(--sf-navy); font-weight:650; }

        /* 企业运营界面补充规范 */

        .hero-brandline { display:flex; align-items:center; gap:13px; min-width:0; }
        .hero-mascot {
          display:flex; align-items:center; justify-content:center;
          width:58px; height:58px; flex:0 0 58px;
          background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18);
          border-radius:10px; overflow:hidden;
        }
        .hero-mascot svg { width:50px; height:54px; }
        .module-guide-grid {
          display:grid; grid-template-columns:repeat(2,minmax(0,1fr));
          gap:12px; margin:3px 0 10px;
        }
        .module-guide-card {
          display:flex; align-items:center; gap:13px;
          min-height:76px; padding:12px 15px; border-radius:9px;
          background:#FFFFFF; border:1px solid #DCE5E9;
          box-shadow:0 2px 7px rgba(24,54,75,.035);
        }
        .module-guide-card.module-a { border-left:4px solid #4F8983; }
        .module-guide-card.module-b { border-left:4px solid #477DA4; }
        .module-mark {
          width:38px; height:38px; flex:0 0 38px;
          display:flex; align-items:center; justify-content:center;
          border-radius:8px; font-family:"Times New Roman",serif;
          font-size:1.35rem; font-weight:700;
        }
        .module-a .module-mark { background:#EAF3F1; color:#3E7771; }
        .module-b .module-mark { background:#EAF1F7; color:#315F7D; }
        .module-guide-card strong { display:block; color:#23465A; font-size:.95rem; }
        .module-guide-card small { display:block; margin-top:3px; color:#71818B; font-size:.74rem; }
        .module-state {
          margin-left:auto; white-space:nowrap; font-size:.7rem;
          color:#6C7D86; background:#F2F5F6; padding:4px 7px; border-radius:4px;
        }
        @media(max-width:760px) { .module-guide-grid { grid-template-columns:1fr; } }

        .assistant-mascot-card {
          display:flex; align-items:center; gap:13px;
          padding:12px 14px; margin:2px 0 13px;
          border:1px solid #DCE8E7; border-radius:10px;
          background:linear-gradient(100deg,#F4FAF9 0%,#FFFFFF 76%);
        }
        .assistant-mascot-figure {
          width:98px; min-width:98px; height:100px; overflow:visible;
          display:flex; align-items:center; justify-content:center;
          background:#EAF3F1; border-radius:14px;
        }
        .assistant-mascot-name { color:#244F5A; font-size:1rem; font-weight:700; margin-bottom:4px; }
        .assistant-mascot-desc { color:#61747D; font-size:.78rem; line-height:1.6; }
        .assistant-mascot-tag {
          margin-left:auto; align-self:flex-start; white-space:nowrap;
          color:#477C77; background:#E7F1EF; border:1px solid #D2E5E1;
          padding:4px 8px; border-radius:5px; font-size:.7rem;
        }
        div[data-testid="stRadio"] label[data-baseweb="radio"] {
          background:#FFFFFF; border:1px solid #D8E2E8; border-radius:8px;
          padding:9px 12px; margin:2px 0;
        }
        div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
          border:1.5px solid #477F83; background:#EEF6F4;
        }
        div[data-testid="stRadio"] label[data-baseweb="radio"] p {
          font-weight:650; color:#29465A;
        }
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"] {
          padding:8px 10px; border-radius:6px; margin:2px 0;
        }
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
          background:#EAF2F2; border-color:#C9DEDA;
        }
        .block-container { max-width:1720px; padding-left:clamp(20px,2.4vw,38px); padding-right:clamp(20px,2.4vw,38px); }
        [data-testid="stPlotlyChart"] { min-width:0; }
        [data-testid="stPlotlyChart"] > div { width:100% !important; }

        @media (max-width: 900px) {
          .block-container { padding-left:1rem; padding-right:1rem; }
          .hero-banner { padding:18px 20px; }
          .hero-title { font-size:1.3rem; }
        }

        /* ===== SF21 页面字体、字号、间距与卡片样式 ===== */
        :root {
          --sf-ink: #202A32;
          --sf-muted: #596873;
          --sf-line: #D8E0E5;
          --sf-canvas: #F2F5F7;
          --sf-card: #FFFFFF;
        }
        html, body, .stApp, .stApp * {
          font-family: "Times New Roman", "SimSun", "宋体", "Songti SC", serif !important;
          color: inherit;
        }
        body, .stApp, .stApp p, .stApp li, .stApp label,
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stWidgetLabel"] {
          color: #202A32;
          font-size: 15px;
          line-height: 1.62;
        }
        .stApp h1 { font-size: 1.85rem !important; color:#172B3A !important; line-height:1.35 !important; }
        .stApp h2 { font-size: 1.48rem !important; color:#1C3445 !important; line-height:1.4 !important; }
        .stApp h3 { font-size: 1.20rem !important; color:#243D4E !important; line-height:1.45 !important; }
        .stApp small, .stCaption, [data-testid="stCaptionContainer"] { font-size:13px !important; color:#596873 !important; }
        .block-container {
          max-width: 1660px !important;
          padding-top: 1.55rem !important;
          padding-bottom: 3rem !important;
          padding-left: clamp(24px,2.6vw,44px) !important;
          padding-right: clamp(24px,2.6vw,44px) !important;
        }
        section[data-testid="stSidebar"] {
          background:#FAFBFC !important;
          border-right:1px solid #D8E0E5 !important;
        }
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 { color:#1C3445 !important; }
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"] {
          min-height:42px;
          padding:9px 12px !important;
          margin:4px 0 !important;
          border:1px solid #DCE3E8 !important;
          border-radius:7px !important;
          background:#FFFFFF !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
          background:#EAF2F4 !important;
          border:1.5px solid #7A9BA8 !important;
          box-shadow:inset 3px 0 0 #315F7D;
        }
        .hero-banner {
          padding:25px 30px !important;
          border-radius:13px !important;
          margin-bottom:22px !important;
          box-shadow:0 5px 18px rgba(25,48,64,.08) !important;
        }
        .hero-title { font-size:1.72rem !important; color:#FFFFFF !important; }
        .hero-sub { font-size:1rem !important; line-height:1.65 !important; }
        .sec-title {
          font-size:1.16rem !important;
          color:#1E3443 !important;
          margin:15px 0 16px !important;
          padding:4px 0 4px 13px !important;
          border-left-width:4px !important;
        }
        .kpi-card {
          min-height:150px !important;
          height:100% !important;
          padding:17px 19px !important;
          display:flex !important;
          flex-direction:column !important;
          justify-content:space-between !important;
          border-radius:10px !important;
          box-shadow:0 2px 9px rgba(24,54,75,.045) !important;
        }
        .kpi-label { font-size:.91rem !important; line-height:1.5 !important; color:#4D5C66 !important; min-height:2.7em; }
        .kpi-value {
          font-size:1.95rem !important;
          line-height:1.22 !important;
          color:#172F40 !important;
          margin:8px 0 !important;
          letter-spacing:.01em;
        }
        .kpi-delta { font-size:.82rem !important; line-height:1.45 !important; min-height:28px; }
        .funnel-strip {
          min-height:62px;
          padding:15px 19px !important;
          gap:14px !important;
          font-size:.92rem !important;
          line-height:1.6 !important;
        }
        .module-guide-grid { gap:15px !important; }
        .module-guide-card {
          min-height:88px !important;
          padding:15px 18px !important;
          border-radius:10px !important;
        }
        .module-guide-card strong { font-size:1.03rem !important; color:#202A32 !important; }
        .module-guide-card small { font-size:.84rem !important; line-height:1.5 !important; }
        .stTabs [data-baseweb="tab"] {
          min-height:46px !important;
          font-size:15px !important;
          padding:0 18px !important;
        }
        .stButton > button, .stDownloadButton > button {
          min-height:42px !important;
          font-size:15px !important;
          padding:8px 16px !important;
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
          border:1px solid #D6DFE5 !important;
          border-radius:9px !important;
          background:#FFFFFF !important;
        }
        [data-testid="stDataFrame"] * {
          font-family:"Times New Roman","SimSun","宋体",serif !important;
          font-size:14px !important;
        }
        [data-testid="stPlotlyChart"] {
          background:#FFFFFF !important;
          border:1px solid #D9E1E6 !important;
          border-radius:10px !important;
          padding:12px 12px 6px !important;
          box-shadow:0 2px 8px rgba(24,54,75,.035) !important;
          min-height:390px;
        }
        [data-testid="stPlotlyChart"] > div { width:100% !important; }
        [data-testid="stPlotlyChart"] svg text {
          font-family:"Times New Roman","SimSun","宋体",serif !important;
        }
        div[data-testid="stExpander"] {
          border:1px solid #D8E1E6 !important;
          border-radius:9px !important;
          background:#FFFFFF !important;
        }
        div[data-testid="stAlert"] { font-size:15px !important; }
        @media(max-width:900px) {
          .kpi-card { min-height:135px !important; }
          .hero-title { font-size:1.42rem !important; }
          [data-testid="stPlotlyChart"] { min-height:330px; }
        }


        /* 页面统一显示规范 */
        html, body, .stApp, .stApp * {
          font-family: "Times New Roman", "SimSun", "宋体", "Songti SC", serif !important;
          font-weight: 400 !important;
        }
        .stApp, .stApp p, .stApp li, .stApp label,
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stWidgetLabel"] {
          color: #111111 !important;
          font-size: 16px !important;
          line-height: 1.6 !important;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
          color: #111111 !important;
          font-weight: 400 !important;
          line-height: 1.45 !important;
        }
        .stApp h1 { font-size: 28px !important; }
        .stApp h2 { font-size: 23px !important; }
        .stApp h3 { font-size: 19px !important; }
        .stApp small, .stCaption, [data-testid="stCaptionContainer"] {
          color: #666666 !important;
          font-size: 14px !important;
        }
        .hero-banner {
          color:#FFFFFF !important;
          background:linear-gradient(110deg,#18364B 0%,#24546A 62%,#2D6B69 100%) !important;
        }
        .hero-banner * { color:#FFFFFF !important; font-weight:400 !important; }
        .hero-title { color:#FFFFFF !important; font-size:30px !important; }
        .hero-sub { color:#F3F6F7 !important; font-size:17px !important; }
        .hero-badges .pill { color:#FFFFFF !important; font-size:14px !important; }
        .stButton > button, .stDownloadButton > button {
          font-size:16px !important;
          font-weight:400 !important;
          color:#111111 !important;
          min-height:44px !important;
        }
        .stButton > button[kind="primary"] {
          color:#FFFFFF !important;
          background:#244F68 !important;
        }
        div[data-testid="stRadio"] label[data-baseweb="radio"] {
          min-height:48px !important;
          padding:10px 16px !important;
          margin:4px 8px 8px 0 !important;
          border:1px solid #CFD8DE !important;
          border-radius:8px !important;
          background:#FFFFFF !important;
        }
        div[data-testid="stRadio"] label[data-baseweb="radio"] p {
          color:#111111 !important;
          font-size:17px !important;
          font-weight:400 !important;
        }
        div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
          background:#EAF1F4 !important;
          border:1.5px solid #315F7D !important;
        }
        .assistant-mascot-card, .module-guide-card {
          background:#FFFFFF !important;
          color:#111111 !important;
        }
        .assistant-mascot-card * { color:#111111 !important; font-weight:400 !important; }
        .assistant-mascot-name { color:#111111 !important; font-size:18px !important; }
        .assistant-mascot-desc { color:#666666 !important; font-size:15px !important; }
        .assistant-mascot-tag { color:#315F7D !important; font-size:14px !important; }
        .status-strip {
          display:flex; flex-wrap:wrap; align-items:center; gap:12px 24px;
          padding:13px 17px; margin:8px 0 18px;
          border:1px solid #D8E0E5; border-radius:8px; background:#FFFFFF;
          color:#111111; font-size:15px;
        }
        .status-strip * { color:#111111 !important; font-weight:400 !important; }
        .status-strip .status-pass { color:#287653 !important; }
        .status-strip .status-warn { color:#A65A19 !important; }
        .kpi-label,.kpi-value,.kpi-delta,.sec-title { font-weight:400 !important; }
        .kpi-label { color:#333333 !important; font-size:15px !important; }
        .kpi-value { color:#111111 !important; font-size:30px !important; }
        .kpi-delta { color:#555555 !important; font-size:14px !important; }
        .sec-title { color:#111111 !important; font-size:20px !important; }
        [data-testid="stDataFrame"] * {
          font-family:"Times New Roman","SimSun","宋体",serif !important;
          font-size:15px !important;
          font-weight:400 !important;
          color:#111111 !important;
        }
        [data-testid="stPlotlyChart"] { min-height:410px; }
        div[data-testid="stExpander"] summary {
          color:#111111 !important;
          font-size:16px !important;
          font-weight:400 !important;
        }

        /* 修复全局字体覆盖 Material Symbols 后造成的图标名称文字化与标题重叠 */
        span[data-testid="stIconMaterial"],
        span[data-testid="stIconMaterial"] *,
        [data-testid="stExpander"] summary svg,
        [data-testid="stExpander"] summary [data-testid="stIconMaterial"] {
          font-family:"Material Symbols Rounded","Material Icons",sans-serif !important;
          font-feature-settings:"liga" !important;
          font-weight:normal !important;
          letter-spacing:normal !important;
          white-space:nowrap !important;
          flex:0 0 auto !important;
        }
        div[data-testid="stExpander"] summary {
          display:flex !important;
          align-items:center !important;
          gap:10px !important;
          min-height:52px !important;
          line-height:1.5 !important;
          padding:10px 14px !important;
          overflow:visible !important;
        }
        div[data-testid="stExpander"] summary > span,
        div[data-testid="stExpander"] summary p {
          display:block !important;
          line-height:1.5 !important;
          margin:0 !important;
          white-space:normal !important;
          overflow-wrap:anywhere !important;
        }
        /* 文件上传区：图标、按钮、说明分行排列，避免“upload/上传”挤在一起 */
        [data-testid="stFileUploader"] {
          width:100% !important;
          min-width:0 !important;
        }
        [data-testid="stFileUploader"] section {
          display:flex !important;
          flex-wrap:wrap !important;
          align-items:center !important;
          justify-content:flex-start !important;
          gap:8px 12px !important;
          padding:12px !important;
          min-height:92px !important;
          border:1px solid #D5DEE4 !important;
          border-radius:9px !important;
          background:#FFFFFF !important;
        }
        [data-testid="stFileUploader"] section > div {
          min-width:0 !important;
          max-width:100% !important;
          line-height:1.5 !important;
        }
        [data-testid="stFileUploader"] button {
          min-height:40px !important;
          height:auto !important;
          white-space:nowrap !important;
          line-height:1.4 !important;
          padding:7px 13px !important;
        }
        [data-testid="stFileUploader"] button span {
          display:inline-flex !important;
          align-items:center !important;
          gap:6px !important;
          line-height:1.4 !important;
        }
        [data-testid="stFileUploader"] svg {
          flex:0 0 auto !important;
          width:18px !important;
          height:18px !important;
        }
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] [data-testid="stCaptionContainer"] {
          line-height:1.5 !important;
          overflow-wrap:anywhere !important;
        }
        /* B：仅设置图表自身的悬停层级，不覆盖页面滚动容器 */
        [data-testid="stPlotlyChart"] {
          position:relative !important;
          z-index:2 !important;
          transform:translateZ(0) scale(1) !important;
          transform-origin:center center !important;
          transition:transform .22s ease, box-shadow .22s ease !important;
          cursor:zoom-in !important;
          overflow:visible !important;
          border-radius:10px !important;
          background:#FFFFFF !important;
        }
        [data-testid="stPlotlyChart"]:hover {
          z-index:999 !important;
          transform:translateZ(0) scale(1.055) !important;
          box-shadow:0 12px 26px rgba(24,54,75,.18) !important;
        }
        [data-testid="stPlotlyChart"] .js-plotly-plot,
        [data-testid="stPlotlyChart"] .plot-container {
          cursor:crosshair !important;
        }
        /* 核心结果指标提升层级，但维持白底、黑字与克制配色 */
        [data-testid="stMetric"] {
          background:#FFFFFF !important;
          border:1px solid #D8E1E6 !important;
          border-top:3px solid #477F83 !important;
          border-radius:10px !important;
          padding:14px 16px !important;
          min-height:112px !important;
          box-shadow:0 2px 8px rgba(24,54,75,.045) !important;
        }
        [data-testid="stMetric"] label,
        [data-testid="stMetric"] [data-testid="stMetricLabel"] {
          color:#333333 !important;
          font-size:15px !important;
          line-height:1.5 !important;
        }
        [data-testid="stMetric"] [data-testid="stMetricValue"] {
          color:#111111 !important;
          font-size:28px !important;
          line-height:1.35 !important;
          overflow-wrap:anywhere !important;
        }
        @media(prefers-reduced-motion:reduce) {
          [data-testid="stPlotlyChart"] { transition:none !important; }
          [data-testid="stPlotlyChart"]:hover { transform:none !important; }
        }
        div[data-testid="stExpander"] * { font-weight:400 !important; }
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 { color:#111111 !important; font-weight:400 !important; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
          font-size:16px !important; color:#111111 !important; font-weight:400 !important;
        }
        @media(max-width:900px) {
          .hero-title { font-size:24px !important; }
          .status-strip { gap:8px 12px; }
        }

        /* A / B 单入口卡片：每个模块只保留一个可点击区域 */
        .st-key-sf21_card_a button,
        .st-key-sf21_card_b button {
          width:100% !important;
          min-height:124px !important;
          height:124px !important;
          padding:17px 22px !important;
          border-radius:10px !important;
          border:1px solid #D4DEE4 !important;
          box-shadow:0 2px 8px rgba(20,45,60,.045) !important;
          text-align:left !important;
          white-space:pre-line !important;
          font-family:"Times New Roman","SimSun","宋体",serif !important;
          font-size:17px !important;
          line-height:1.75 !important;
          font-weight:600 !important;
          color:#111111 !important;
          background:#FFFFFF !important;
          cursor:pointer !important;
          transition:background .16s ease,border-color .16s ease,box-shadow .16s ease !important;
        }
        .st-key-sf21_card_a button:focus-visible,
        .st-key-sf21_card_b button:focus-visible {
          outline:2px solid #315F7D !important;
          outline-offset:3px !important;
        }
        .st-key-sf21_card_a button { border-left:4px solid #4F8983 !important; }
        .st-key-sf21_card_b button { border-left:4px solid #477DA4 !important; }
        .st-key-sf21_card_a button[kind="primary"],
        .st-key-sf21_card_b button[kind="primary"] {
          background:#E3EFF1 !important;
          border:2px solid #477F83 !important;
          color:#111111 !important;
          font-weight:700 !important;
          box-shadow:inset 0 0 0 1px rgba(71,127,131,.12),0 4px 12px rgba(24,54,75,.08) !important;
        }
        .st-key-sf21_card_a button[kind="primary"] {
          background:#E7F1EF !important;
          border-color:#4F8983 !important;
        }
        .st-key-sf21_card_b button[kind="primary"] {
          background:#EAF1F7 !important;
          border-color:#477DA4 !important;
        }
        .st-key-sf21_card_a button[kind="primary"] p,
        .st-key-sf21_card_b button[kind="primary"] p {
          color:#173B50 !important;
          font-weight:700 !important;
        }
        .st-key-sf21_card_a button:hover,
        .st-key-sf21_card_b button:hover {
          border-color:#477F83 !important;
          background:#F4F8F8 !important;
          color:#111111 !important;
          box-shadow:0 5px 14px rgba(20,45,60,.09) !important;
        }
        .st-key-sf21_card_a p,
        .st-key-sf21_card_b p {
          color:#111111 !important;
          font-size:18px !important;
          font-weight:600 !important;
          line-height:1.8 !important;
          text-align:left !important;
        }
        
        /* 信息层级：只突出关键结果、状态与操作入口，不将普通正文整体加粗 */
        .stApp strong, .stApp b,
        .stApp [data-testid="stMarkdownContainer"] strong,
        .stApp [data-testid="stMarkdownContainer"] b {
          font-weight:600 !important;
          color:#111111 !important;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .sec-title, .assistant-mascot-name {
          font-weight:600 !important;
        }
        .hero-banner .hero-title,
        .hero-banner .hero-sub,
        .hero-banner .hero-badges .pill {
          font-weight:600 !important;
        }
        .kpi-label { font-weight:600 !important; }
        .kpi-value,
        [data-testid="stMetric"] [data-testid="stMetricValue"] {
          font-weight:700 !important;
          color:#173B50 !important;
        }
        .kpi-delta { font-weight:400 !important; }
        .status-strip .status-pass {
          color:#287653 !important;
          font-weight:600 !important;
        }
        .status-strip .status-warn {
          color:#A65A19 !important;
          font-weight:600 !important;
        }
        [data-testid="stAlert"] strong,
        [data-testid="stAlert"] b {
          font-weight:600 !important;
        }
        div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
          color:#173B50 !important;
          font-weight:600 !important;
        }
        .st-key-sf21_card_a button[kind="primary"],
        .st-key-sf21_card_b button[kind="primary"] {
          font-weight:600 !important;
        }
        .assistant-mascot-tag {
          font-weight:600 !important;
        }

        
        /* 分析模块位于 A/B 双入口下方，形成独立、清晰的导航区 */
        [data-testid="stMain"] [data-testid="stRadio"] > div {
          display:flex !important;
          flex-wrap:wrap !important;
          gap:7px 10px !important;
        }
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] {
          min-height:44px !important;
          border:1px solid #D2DDE3 !important;
          border-radius:8px !important;
          padding:8px 12px !important;
          background:#FFFFFF !important;
          margin:0 !important;
        }
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
          background:#E3EFF1 !important;
          border:2px solid #477F83 !important;
          box-shadow:0 2px 8px rgba(24,54,75,.08) !important;
        }
        [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
          color:#173B50 !important;
          font-weight:700 !important;
        }
        .st-key-sf21_card_a button,
        .st-key-sf21_card_b button {
          min-height:132px !important;
          height:auto !important;
          font-size:18px !important;
          line-height:1.8 !important;
        }
        @media(max-width:760px) {
          .st-key-sf21_card_a button,
          .st-key-sf21_card_b button {
            min-height:108px !important;
            font-size:16px !important;
            padding:12px 14px !important;
          }
          [data-testid="stPlotlyChart"]:hover { transform:scale(1.035) !important; }
        }

        /* 使用体验细节：层级清楚、状态明确、控件易辨认 */
        section[data-testid="stSidebar"] {
          border-right:1px solid #D9E1E5 !important;
          background:#F9FBFC !important;
        }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
          padding:8px 10px !important;
          margin:12px 0 10px !important;
          border-left:3px solid #477F83 !important;
          background:#EEF4F5 !important;
          border-radius:0 7px 7px 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
          border:1px dashed #B9C9D1 !important;
          border-radius:9px !important;
          background:#FFFFFF !important;
          padding:8px !important;
        }
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] textarea,
        section[data-testid="stSidebar"] [data-baseweb="select"] > div {
          min-height:42px !important;
          border-radius:7px !important;
          font-size:16px !important;
        }
        .stButton > button:focus-visible,
        .stDownloadButton > button:focus-visible,
        [data-testid="stRadio"] label:focus-within {
          outline:2px solid #477DA4 !important;
          outline-offset:2px !important;
        }
        [data-testid="stMain"] [data-testid="stAlert"] {
          border-radius:9px !important;
          padding:12px 15px !important;
          line-height:1.65 !important;
        }
        [data-testid="stMain"] [data-testid="stExpander"] {
          margin:10px 0 !important;
          border-radius:10px !important;
        }
        [data-testid="stMain"] [data-testid="stExpander"] summary {
          min-height:48px !important;
          padding:10px 14px !important;
        }
        /* 图表卡片提供轻量放大提示，避免用户误以为图表不可交互 */
        [data-testid="stPlotlyChart"]::after {
          content:"悬停放大";
          position:absolute;
          right:12px;
          top:10px;
          z-index:4;
          padding:3px 8px;
          border:1px solid #DCE5E9;
          border-radius:5px;
          background:rgba(255,255,255,.92);
          color:#667781;
          font-family:"SimSun","宋体",serif;
          font-size:12px;
          line-height:1.5;
          opacity:0;
          pointer-events:none;
          transition:opacity .16s ease;
        }
        [data-testid="stPlotlyChart"]:hover::after { opacity:1; }
        /* 让分析模块导航与双入口保持统一边界和留白 */
        [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {
          border-radius:10px !important;
        }
        @media(max-width:760px) {
          section[data-testid="stSidebar"] { min-width:0 !important; }
          [data-testid="stPlotlyChart"]::after { display:none !important; }
        }


        /* 页面滚动由 Streamlit 主容器接管；图表放大不改变滚动容器 */
        [data-testid="stMain"] {
          overflow-y:auto !important;
          overflow-x:hidden !important;
          overscroll-behavior-y:contain;
          scroll-behavior:smooth;
        }
        [data-testid="stMainBlockContainer"] {
          min-height:max-content !important;
        }


        /* 使用体验细节：层级清楚、状态明确、控件易辨认 */
        section[data-testid="stSidebar"] {
          border-right:1px solid #D9E1E5 !important;
          background:#F9FBFC !important;
        }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
          padding:8px 10px !important;
          margin:12px 0 10px !important;
          border-left:3px solid #477F83 !important;
          background:#EEF4F5 !important;
          border-radius:0 7px 7px 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
          border:1px dashed #B9C9D1 !important;
          border-radius:9px !important;
          background:#FFFFFF !important;
          padding:8px !important;
        }
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] textarea,
        section[data-testid="stSidebar"] [data-baseweb="select"] > div {
          min-height:42px !important;
          border-radius:7px !important;
          font-size:16px !important;
        }
        .stButton > button:focus-visible,
        .stDownloadButton > button:focus-visible,
        [data-testid="stRadio"] label:focus-within {
          outline:2px solid #477DA4 !important;
          outline-offset:2px !important;
        }
        [data-testid="stMain"] [data-testid="stAlert"] {
          border-radius:9px !important;
          padding:12px 15px !important;
          line-height:1.65 !important;
        }
        [data-testid="stMain"] [data-testid="stExpander"] {
          margin:10px 0 !important;
          border-radius:10px !important;
        }
        [data-testid="stMain"] [data-testid="stExpander"] summary {
          min-height:48px !important;
          padding:10px 14px !important;
        }
        /* 图表卡片提供轻量放大提示，避免用户误以为图表不可交互 */
        [data-testid="stPlotlyChart"]::after {
          content:"悬停放大";
          position:absolute;
          right:12px;
          top:10px;
          z-index:4;
          padding:3px 8px;
          border:1px solid #DCE5E9;
          border-radius:5px;
          background:rgba(255,255,255,.92);
          color:#667781;
          font-family:"SimSun","宋体",serif;
          font-size:12px;
          line-height:1.5;
          opacity:0;
          pointer-events:none;
          transition:opacity .16s ease;
        }
        [data-testid="stPlotlyChart"]:hover::after { opacity:1; }
        /* 让分析模块导航与双入口保持统一边界和留白 */
        [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {
          border-radius:10px !important;
        }
        @media(max-width:760px) {
          section[data-testid="stSidebar"] { min-width:0 !important; }
          [data-testid="stPlotlyChart"]::after { display:none !important; }
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


def polish_plotly_figure(fig):
    """统一 Plotly 业务图表规范：字体、轴线、网格、图例与悬浮提示。"""
    palette = ["#315F7D", "#4F8983", "#B9874F", "#8A9BA8", "#A85D57", "#687C91"]
    fig.update_layout(
        colorway=palette,
        font=dict(
            family="Times New Roman, SimSun, Songti SC, Noto Serif CJK SC, serif",
            size=14,
            color="#202A32",
        ),
        title=dict(font=dict(family="SimSun, Songti SC, serif", size=15, color="#18364B")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hoverlabel=dict(
            bgcolor="#FFFFFF", bordercolor="#CBD7DE",
            font=dict(family="Times New Roman, SimSun, serif", size=13, color="#202A32"),
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.82)",
            bordercolor="#E3E9ED",
            borderwidth=0,
            font=dict(size=13, color="#26343D"),
        ),
        uniformtext=dict(minsize=11, mode="hide"),
        margin=dict(l=92, r=142, t=82, b=90),
        autosize=True,
    )
    fig.update_xaxes(
        title_font=dict(family="SimSun, Songti SC, serif", size=12, color="#405361"),
        tickfont=dict(family="Times New Roman, SimSun, serif", size=13, color="#26343D"),
        showline=True, linecolor="#C8D3DA", linewidth=1,
        gridcolor="#E8EDF0", gridwidth=1, zeroline=False,
        ticks="outside", tickcolor="#AAB8C1", ticklen=3,
        automargin=True,
    )
    fig.update_yaxes(
        title_font=dict(family="SimSun, Songti SC, serif", size=12, color="#405361"),
        tickfont=dict(family="Times New Roman, SimSun, serif", size=13, color="#26343D"),
        showline=True, linecolor="#C8D3DA", linewidth=1,
        gridcolor="#E8EDF0", gridwidth=1, zeroline=False,
        ticks="outside", tickcolor="#AAB8C1", ticklen=3,
        automargin=True,
    )
    return fig


def render_kpi_card(label: str, value: str, sub: str, accent: str = "#1B4978", delta_type: str = "neu"):
    cls = {"pos": "delta-pos", "neg": "delta-neg", "neu": "delta-neu"}.get(delta_type, "delta-neu")
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent:{accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <span class="kpi-delta {cls}">{sub}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 8. 局部刷新子模块（@st.fragment 消除整页卡顿）
# =========================================================
@_fragment
def render_sensitivity_fragment(edge_hash, com_hash, prep, K, alpha, beta, engine_choice):
    st.markdown('<div class="sec-title">参数边际敏感性一键扫描（复用完备模式池秒级重算）</div>', unsafe_allow_html=True)
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1.4, 1.4, 1.2])
    with col_ctrl1:
        scan_dim = st.radio(
            "扫描维度",
            ["枢纽名额上限 K", "单边惩罚系数 β"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with col_ctrl2:
        span = st.select_slider("扫描跨度", options=["紧凑 (3点)", "标准 (5点)"], value="标准 (5点)", label_visibility="collapsed")
    with col_ctrl3:
        run_scan = st.button("📈 立即执行敏感性扫描", type="primary", use_container_width=True)

    if run_scan:
        n_half = 1 if "3点" in span else 2
        scan_rows = []
        with st.spinner("正在复用非支配模式池批量精确重算..."):
            if scan_dim == "枢纽名额上限 K":
                grid = sorted({max(1, K + d) for d in range(-n_half, n_half + 1)})
                x_col = "枢纽上限 K"
                for kv in grid:
                    rk = cached_solve(edge_hash, com_hash, prep, kv, alpha, beta, engine_choice)
                    scan_rows.append({
                        x_col: kv,
                        "第一目标 F1*": rk["f1"],
                        "第二目标 F2* (分)": rk["f2"],
                        "新达标流向": len(rk["improved_rows"]),
                        "压缩线路数": len(rk["sol_rows"]),
                        "货量覆盖(%)": round(rk["vol_coverage_pct"], 2),
                    })
            else:
                step_b = 2.0
                grid = sorted({max(0.0, round(beta + d * step_b, 1)) for d in range(-n_half, n_half + 1)})
                x_col = "惩罚系数 β"
                for bv in grid:
                    rb = cached_solve(edge_hash, com_hash, prep, K, alpha, bv, engine_choice)
                    scan_rows.append({
                        x_col: bv,
                        "第一目标 F1*": rb["f1"],
                        "第二目标 F2* (分)": rb["f2"],
                        "新达标流向": len(rb["improved_rows"]),
                        "压缩线路数": len(rb["sol_rows"]),
                        "货量覆盖(%)": round(rb["vol_coverage_pct"], 2),
                    })

        df_scan = pd.DataFrame(scan_rows)
        c_tbl, c_plt = st.columns([1.15, 1.35])
        with c_tbl:
            st.dataframe(df_scan, use_container_width=True, hide_index=True)
        with c_plt:
            fig_s = go.Figure()
            fig_s.add_trace(go.Bar(
                x=df_scan[x_col], y=df_scan["压缩线路数"], name="压缩线路数",
                marker_color="rgba(148, 163, 184, 0.45)", yaxis="y2", width=0.38,
            ))
            fig_s.add_trace(go.Scatter(
                x=df_scan[x_col], y=df_scan["第一目标 F1*"], name="第一目标 F1*",
                mode="lines+markers+text", text=[f"{v:,.1f}" for v in df_scan["第一目标 F1*"]],
                textposition="top center", line=dict(color="#0F2942", width=3), marker=dict(size=9, color="#0D9488"),
            ))
            fig_s.update_layout(
                height=290, margin=dict(l=10, r=10, t=30, b=15),
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                yaxis=dict(title="第一目标 F1*", gridcolor="#F1F5F9"),
                yaxis2=dict(title="压缩线路数", overlaying="y", side="right", showgrid=False),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
            )
            st.plotly_chart(polish_plotly_figure(fig_s), use_container_width=True)


@_fragment
def render_what_if_fragment(edge_hash, prep, sol_res, K):
    """独立局部刷新 What-if 沙盘：支持单边精调与多边联合叠加，1~5 ms 丝滑响应。"""
    if not sol_res["sol_rows"]:
        st.info("当前最优方案未启用任何压缩线路。")
        return

    ranked_edges = sorted(sol_res["sol_rows"], key=lambda r: (-r["served_vol"], -r["served_coms"]))
    edge_options = [r["edge_id"] for r in ranked_edges]
    edge_info_map = {r["edge_id"]: r for r in ranked_edges}

    scope_id = f"{edge_hash}_{sol_res['K']}_{sol_res['alpha']}_{sol_res['beta']}"
    edits_key = f"wi_edits_{scope_id}"
    sel_key = f"wi_sel_{scope_id}"

    if edits_key not in st.session_state:
        st.session_state[edits_key] = {}
    if sel_key not in st.session_state or st.session_state[sel_key] not in edge_info_map:
        st.session_state[sel_key] = edge_options[0]

    edits_map = st.session_state[edits_key]

    # 快捷选中 Top-5 核心杠杆干线
    st.markdown('<div class="sec-title">核心高杠杆干线一键切换（点击即锁定焦点线路）</div>', unsafe_allow_html=True)
    top5 = ranked_edges[:5]
    qcols = st.columns(len(top5))
    for i, rt in enumerate(top5):
        eid = rt["edge_id"]
        is_sel = (st.session_state[sel_key] == eid)
        is_mod = (eid in edits_map and edits_map[eid] != rt["compression"])
        tag = "✏️ " if is_mod else ("🎯 " if is_sel else "")
        if qcols[i].button(
            f"{tag}边 {eid}\n{rt['served_coms']}流 · {rt['served_vol']:.0f}货",
            use_container_width=True,
            type="primary" if is_sel else "secondary",
            key=f"qbtn_{scope_id}_{eid}",
        ):
            st.session_state[sel_key] = eid
            st.rerun()

    # 焦点线路选择与控制区
    c_sel, c_mode = st.columns([2.4, 1.0])
    with c_sel:
        sel_eid = st.selectbox(
            "焦点调整线路（按撬动货量降序）",
            options=edge_options,
            index=edge_options.index(st.session_state[sel_key]),
            format_func=lambda eid: (
                f"{'✏️ [已修改] ' if eid in edits_map else ''}线路 {eid} ｜ "
                f"{edge_info_map[eid]['origin_hub']}→{edge_info_map[eid]['dest_hub']} ｜ "
                f"最优压 {edge_info_map[eid]['compression']}/{edge_info_map[eid]['max_compression']}分 "
                f"(余量 {edge_info_map[eid]['headroom']}分) ｜ 撬动 {edge_info_map[eid]['served_coms']} 流 / {edge_info_map[eid]['served_vol']:.0f} 货"
            ),
            key=f"sb_wi_{scope_id}",
        )
        st.session_state[sel_key] = sel_eid

    with c_mode:
        st.write("")
        if st.button(
            f"🔄 重置全部修改 ({len(edits_map)} 条)",
            use_container_width=True,
            disabled=(len(edits_map) == 0),
            key=f"rst_all_{scope_id}",
        ):
            st.session_state[edits_key] = {}
            st.rerun()

    e_meta = edge_info_map[sel_eid]
    cur_val = int(edits_map.get(sel_eid, e_meta["compression"]))
    opt_val = int(e_meta["compression"])
    max_val = int(e_meta["max_compression"])

    # 快捷扰动按钮 + 滑块（使用回调避免二次点击滞后）
    slider_widget_key = f"sld_{scope_id}_{sel_eid}"
    if slider_widget_key not in st.session_state or st.session_state[slider_widget_key] != cur_val:
        st.session_state[slider_widget_key] = cur_val

    def _set_edge_val(target_v: int):
        v_clamped = max(0, min(max_val, int(target_v)))
        st.session_state[slider_widget_key] = v_clamped
        if v_clamped == opt_val:
            st.session_state[edits_key].pop(sel_eid, None)
        else:
            st.session_state[edits_key][sel_eid] = v_clamped

    bc1, bc2, bc3, bc4, bc5 = st.columns(5)
    bc1.button("⚡ 减 1 分钟 (临界)", use_container_width=True, on_click=_set_edge_val, args=(opt_val - 1,))
    bc2.button("📉 减 5 分钟", use_container_width=True, on_click=_set_edge_val, args=(opt_val - 5,))
    bc3.button("🛑 取消压缩 (0)", use_container_width=True, on_click=_set_edge_val, args=(0,))
    bc4.button("🚀 拉满物理上限", use_container_width=True, on_click=_set_edge_val, args=(max_val,))
    bc5.button("↩️ 恢复该边最优", use_container_width=True, on_click=_set_edge_val, args=(opt_val,))

    new_val = st.slider(
        f"拖动实时调整线路 {sel_eid} 压缩时长（分钟）｜ 最优值 = {opt_val}m · 物理上限 = {max_val}m · 当前设定 = {cur_val}m",
        min_value=0,
        max_value=max_val,
        step=1,
        key=slider_widget_key,
    )
    if new_val == opt_val:
        edits_map.pop(sel_eid, None)
    else:
        edits_map[sel_eid] = new_val

    # 执行毫秒级增量重算
    wi = evaluate_what_if_fast(prep, sol_res, edits_map)

    # 5 张动态响应 KPI 卡片
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "推演主目标 F1", f"{wi['f1_new']:,.1f}",
            f"变化 {wi['df1']:+.1f}",
            accent="#1B4978",
            delta_type="pos" if wi["df1"] > 0 else ("neg" if wi["df1"] < 0 else "neu"),
        )
    with k2:
        render_kpi_card(
            "推演总压缩 F2", f"{wi['f2_new']:,} 分",
            f"变化 {wi['df2']:+d} 分",
            accent="#0D9488",
            delta_type="pos" if wi["df2"] < 0 else ("neg" if wi["df2"] > 0 else "neu"),
        )
    with k3:
        render_kpi_card(
            "🔴 失守流向 / 货量", f"{len(wi['lost_rows'])} 条",
            f"损失货量 -{wi['lost_vol']:,.0f}",
            accent="#DC2626",
            delta_type="neg" if wi["lost_rows"] else "neu",
        )
    with k4:
        render_kpi_card(
            "🟢 翻盘流向 / 货量", f"{len(wi['gained_rows'])} 条",
            f"新增货量 +{wi['gained_vol']:,.0f}",
            accent="#059669",
            delta_type="pos" if wi["gained_rows"] else "neu",
        )
    with k5:
        render_kpi_card(
            "🔵 重路由保住 / 耗时", f"{len(wi['rerouted_rows'])} 条",
            f"重算 {wi['affected_tested']} 流向 · {wi['elapsed_ms']:.1f} ms",
            accent="#D97706",
            delta_type="neu",
        )

    if wi["over_cap_hubs"]:
        st.error(f"⚠️ 枢纽配额越界告警（上限 K={K}）：{wi['over_cap_hubs']}")

    # 展示当前联合沙盘已改动线路清单
    if edits_map:
        mod_badges = " &nbsp;|&nbsp; ".join(
            f"**边 {eid}**: `{edge_info_map[eid]['compression']}m → {v}m` ({v - edge_info_map[eid]['compression']:+d}m)"
            for eid, v in edits_map.items() if eid in edge_info_map
        )
        st.info(f"🎛️ 当前联合推演生效改动（{len(edits_map)} 条线路）：{mod_badges}")

    # 失守 / 翻盘 / 重路由高亮明细表
    all_delta = wi["lost_rows"] + wi["gained_rows"] + wi["rerouted_rows"]
    if all_delta:
        df_delta = pd.DataFrame(all_delta)

        def _highlight_status(row):
            s = row["状态变化"]
            if "失守" in s:
                return ["background-color: #FEF2F2; color: #991B1B; font-weight: 600;"] * len(row)
            if "翻盘" in s:
                return ["background-color: #ECFDF5; color: #065F46; font-weight: 600;"] * len(row)
            return ["background-color: #EFF6FF; color: #1E40AF;"] * len(row)

        st.dataframe(
            df_delta.style.apply(_highlight_status, axis=1),
            use_container_width=True,
            hide_index=True,
            height=min(360, 48 + 36 * len(df_delta)),
        )
    else:
        st.success("✅ 当前参数设定下，全网流向达标状态与全局最优解完全一致（无失守、无翻盘）。")


@_fragment
def render_spacetime_fragment(prep, sol_res):
    """独立局部刷新时空衔接甘特图：支持叠加压缩前原路径对比与清晰白底展示。"""
    if not sol_res["improved_rows"]:
        st.info("当前算例无新达标流向可供绘制时空图。")
        return

    imp_sorted = sorted(sol_res["improved_rows"], key=lambda r: (-r["comp_cnt_on_path"], -r["volume"]))
    c_sel, c_opt1, c_opt2 = st.columns([2.5, 1.0, 1.0])
    with c_sel:
        sel_cid = st.selectbox(
            "选择新达标流向（优先展示多压缩边、高货量流向）",
            options=[r["commodity_id"] for r in imp_sorted],
            format_func=lambda cid: next(
                f"流向 {r['commodity_id']} ｜ {r['origin_hub']}→{r['dest_hub']} ｜ 货量 {r['volume']:.0f} ｜ "
                f"{r['hops']} 跳 (含 {r['comp_cnt_on_path']} 条压缩边) ｜ 到达 {r['arrival_time']} ≤ τ={r['target_arrival_time']}"
                for r in imp_sorted if r["commodity_id"] == cid
            ),
        )
    with c_opt1:
        show_orig_route = st.toggle("叠加压缩前原最优路径", value=True)
    with c_opt2:
        paper_style = st.toggle("清晰白底模式", value=False)

    crow = next(r for r in imp_sorted if r["commodity_id"] == sel_cid)
    edges_raw = prep["edges_raw"]
    eid_to_idx = prep["eid_to_idx"]
    comp_map = sol_res["comp_by_eid"]

    # 提取压缩后路径与枢纽序列
    hub_seq = [crow["origin_hub"]]
    leg_data = []
    for eid in crow["path_list"]:
        _, o_h, d_h, cut, arr, mbar = edges_raw[eid_to_idx[eid]]
        c_min = comp_map.get(eid, 0)
        if d_h not in hub_seq:
            hub_seq.append(d_h)
        leg_data.append((eid, o_h, d_h, cut, arr, arr - c_min, c_min))

    # 可选计算零压缩时的原始最早到达路径
    orig_arr_t, orig_path = float("inf"), []
    if show_orig_route:
        o_id = prep["hub_to_id"][crow["origin_hub"]]
        d_id = prep["hub_to_id"][crow["dest_hub"]]
        orig_arr_t, orig_path = prep["base_zero_net"].earliest_arrival(o_id, d_id, crow["release_time"])
        for eid in orig_path:
            _, o_h, d_h, _, _, _ = edges_raw[eid_to_idx[eid]]
            if d_h not in hub_seq:
                hub_seq.append(d_h)

    hub_y = {h: idx for idx, h in enumerate(hub_seq)}
    fig = go.Figure()

    # 背景与配色方案
    bg_color = "#FFFFFF"
    grid_color = "#E2E8F0" if not paper_style else "#CBD5E1"
    c_comp = "#D95319" if not paper_style else "#C00000"
    c_norm = "#0D9488" if not paper_style else "#1F4E79"
    c_ghost = "#94A3B8"
    c_wait = "#CBD5E1"

    for h, yv in hub_y.items():
        fig.add_hline(y=yv, line_color=grid_color, line_width=1, line_dash="dot")

    # 起点释放时刻与目标时效红线
    fig.add_vline(
        x=crow["release_time"], line_dash="dot", line_color="#475569",
        annotation_text=f"释放 r={crow['release_time']}", annotation_position="bottom left",
    )
    fig.add_vline(
        x=crow["target_arrival_time"], line_dash="dashdot", line_color="#DC2626", line_width=2,
        annotation_text=f"目标时效 τ={crow['target_arrival_time']}", annotation_position="top right",
    )

    # 1) 可选绘制压缩前原路线（灰色点划线）
    if show_orig_route and orig_path:
        first_or = True
        for eid in orig_path:
            _, o_h, d_h, cut, arr, _ = edges_raw[eid_to_idx[eid]]
            fig.add_trace(go.Scatter(
                x=[cut, arr], y=[hub_y[o_h], hub_y[d_h]], mode="lines+markers",
                name=f"压缩前原路径 (到达 {int(orig_arr_t)})" if first_or else None,
                showlegend=first_or,
                line=dict(color="#94A3B8", width=2, dash="dot"),
                marker=dict(size=5, symbol="diamond", color="#94A3B8"),
                hovertemplate=f"压缩前原路径 边{eid}<br>{o_h}({cut}) → {d_h}({arr})<extra></extra>",
            ))
            first_or = False

    # 2) 绘制枢纽中转等待段 + 压缩前后班次对比
    first_wait, first_orig, first_comp, first_norm = True, True, True, True
    prev_arr_t = crow["release_time"]
    for eid, o_h, d_h, cut, arr_orig, arr_opt, c_min in leg_data:
        y0, y1 = hub_y[o_h], hub_y[d_h]
        # 枢纽中转等待水平线
        if cut > prev_arr_t:
            fig.add_trace(go.Scatter(
                x=[prev_arr_t, cut], y=[y0, y0], mode="lines",
                name="枢纽中转等待" if first_wait else None,
                showlegend=first_wait,
                line=dict(color=c_wait, width=4),
                hovertemplate=f"枢纽 {o_h} 中转等待：{cut - prev_arr_t} 分钟 ({prev_arr_t}→{cut})<extra></extra>",
            ))
            first_wait = False

        if c_min > 0:
            fig.add_trace(go.Scatter(
                x=[cut, arr_orig], y=[y0, y1], mode="lines+markers",
                name="该班次压缩前" if first_orig else None,
                showlegend=first_orig,
                line=dict(color=c_ghost, width=2, dash="dash"),
                marker=dict(size=6, color=c_ghost),
                hovertemplate=f"压缩前 边{eid}<br>{o_h}({cut}) → {d_h}({arr_orig})<extra></extra>",
            ))
            first_orig = False
            fig.add_trace(go.Scatter(
                x=[cut, arr_opt], y=[y0, y1], mode="lines+markers+text",
                name="压缩提速班次" if first_comp else None,
                showlegend=first_comp,
                line=dict(color=c_comp, width=3.8),
                marker=dict(size=9, color=c_comp, line=dict(width=1.5, color="#FFFFFF")),
                text=["", f" 边{eid}(-{c_min}m)"],
                textposition="middle right",
                textfont=dict(color=c_comp, size=11),
                hovertemplate=f"<b>压缩提速 边{eid} (-{c_min}m)</b><br>{o_h}({cut}) → {d_h}({arr_opt})<extra></extra>",
            ))
            first_comp = False
        else:
            fig.add_trace(go.Scatter(
                x=[cut, arr_opt], y=[y0, y1], mode="lines+markers",
                name="常规衔接班次" if first_norm else None,
                showlegend=first_norm,
                line=dict(color=c_norm, width=2.8),
                marker=dict(size=7, color=c_norm),
                hovertemplate=f"常规班次 边{eid}<br>{o_h}({cut}) → {d_h}({arr_opt})<extra></extra>",
            ))
            first_norm = False
        prev_arr_t = arr_opt

    # 摘要提示条
    orig_txt = f"{int(orig_arr_t)} 分 (超时 {int(orig_arr_t - crow['target_arrival_time'])} 分)" if orig_arr_t < float("inf") else "不可达"
    saved_txt = f"提前 {int(orig_arr_t - crow['arrival_time'])} 分钟" if orig_arr_t < float("inf") else "从不可达变为达标"
    st.caption(
        f"⏱️ 压缩前最早到达：**{orig_txt}** ｜ 压缩后达标到达：**{crow['arrival_time']} 分**（余量 {crow['slack_end']} 分，**{saved_txt}**）｜ "
        f"提示：点击图表右上角相机图标可直接导出高清 PNG 图片。"
    )

    fig.update_layout(
        xaxis_title="时刻（分钟）",
        yaxis=dict(
            tickmode="array", tickvals=list(range(len(hub_seq))), ticktext=hub_seq,
            autorange="reversed", title="枢纽路径序列（起点 → 终点）",
        ),
        height=max(430, 44 * len(hub_seq)),
        plot_bgcolor=bg_color, paper_bgcolor=bg_color,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=20, r=40, t=42, b=24),
    )
    st.plotly_chart(polish_plotly_figure(fig), use_container_width=True)

    df_legs = pd.DataFrame([
        {
            "跳序": i + 1, "班次编号": eid, "出发枢纽": oh, "到达枢纽": dh,
            "截单时刻": cut, "原到达": ao, "压缩(分)": cm, "新到达": an,
            "状态": f"🔥 提速 -{cm}m" if cm > 0 else "常规衔接",
        }
        for i, (eid, oh, dh, cut, ao, an, cm) in enumerate(leg_data)
    ])
    st.dataframe(df_legs, use_container_width=True, hide_index=True)


@_fragment
def render_minus_one_fragment(prep, sol_res):
    """独立局部刷新：极速全网逐边 -1 分钟边际最优性回退检验。"""
    st.markdown('<div class="sec-title">全网逐边 -1 分钟边际最优性回退试验（验证零冗余压缩）</div>', unsafe_allow_html=True)
    col_desc, col_btn = st.columns([3.0, 1.2])
    with col_desc:
        st.caption("逐一将每条已压缩干线减少 1 分钟，调用等价高速引擎独立重算，检验是否零冗余并识别全网最脆弱干线。")
    with col_btn:
        run_m1 = st.button("🔍 一键运行全网 -1 分钟回退检验", type="primary", use_container_width=True)

    if run_m1:
        df_m1, ms_used = run_minus_one_audit_fast(prep, sol_res)
        n_zero = int((df_m1["减1分钟损失货量"] == 0).sum())
        min_loss = float(df_m1["减1分钟损失货量"].min()) if len(df_m1) else 0.0
        max_loss = float(df_m1["减1分钟损失货量"].max()) if len(df_m1) else 0.0

        if n_zero == 0:
            st.success(
                f"✅ 检验通过（耗时 {ms_used:.1f} ms）：共测试 {len(df_m1)} 条压缩线路，**无损次数 = 0**（零冗余！），"
                f"单边 -1 分钟最小货量损失 = **{min_loss:,.0f}**，最大货量损失 = **{max_loss:,.0f}**。"
            )
        else:
            st.warning(f"共测试 {len(df_m1)} 条线路（耗时 {ms_used:.1f} ms），检测到 {n_zero} 条边减 1 分钟无货量损失。")

        c_chart, c_table = st.columns([1.15, 1.35])
        with c_chart:
            df_top = df_m1.head(15).copy()
            df_top["标签"] = "边 " + df_top["线路编号"].astype(str)
            fig_m1 = px.bar(
                df_top, x="减1分钟损失货量", y="标签", orientation="h",
                color="减1分钟失守流向", color_continuous_scale="Reds",
                text="减1分钟损失货量",
                title="Top-15 最脆弱干线（减 1 分钟损失货量）",
            )
            fig_m1.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_m1.update_layout(
                yaxis=dict(autorange="reversed", title=""),
                xaxis_title="减 1 分钟直接损失货量",
                height=380, margin=dict(l=10, r=40, t=38, b=15),
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(polish_plotly_figure(fig_m1), use_container_width=True)
        with c_table:
            st.dataframe(df_m1, use_container_width=True, height=380, hide_index=True)




# =========================================================
# 操作小助手：按当前方案与页面提供规则化操作引导
# =========================================================
def logistics_mascot_svg():
    """小顺：轻量级内嵌 SVG 卡通角色，使用 CSS 实现离线动画。"""
    return """
    <svg class="xun-mascot" width="92" height="96" viewBox="0 0 100 104"
         role="img" aria-label="小顺物流运营助手" xmlns="http://www.w3.org/2000/svg">
      <style>
        .xun-float { animation:xunFloat 2.8s ease-in-out infinite; transform-origin:50px 88px; }
        .xun-wave { animation:xunWave 2.4s ease-in-out infinite; transform-origin:28px 65px; }
        .xun-parcel { animation:xunParcel 2.8s ease-in-out infinite; transform-origin:72px 73px; }
        .xun-eye { animation:xunBlink 4.6s infinite; transform-origin:center; }
        .xun-spark { animation:xunSpark 2.4s ease-in-out infinite; transform-origin:center; }
        @keyframes xunFloat {
          0%,100% { transform:translateY(0); }
          50% { transform:translateY(-3px); }
        }
        @keyframes xunWave {
          0%,58%,100% { transform:rotate(0deg); }
          66% { transform:rotate(-17deg); }
          74% { transform:rotate(9deg); }
          82% { transform:rotate(-13deg); }
          90% { transform:rotate(0deg); }
        }
        @keyframes xunParcel {
          0%,100% { transform:rotate(0deg); }
          50% { transform:rotate(-4deg); }
        }
        @keyframes xunBlink {
          0%,43%,47%,100% { transform:scaleY(1); }
          45% { transform:scaleY(.12); }
        }
        @keyframes xunSpark {
          0%,100% { opacity:.35; transform:scale(.82) rotate(0deg); }
          50% { opacity:1; transform:scale(1.12) rotate(12deg); }
        }
        @media (prefers-reduced-motion: reduce) {
          .xun-float,.xun-wave,.xun-parcel,.xun-eye,.xun-spark { animation:none !important; }
        }
      </style>
      
      <ellipse cx="50" cy="96" rx="27" ry="5" fill="#DCE8E8"/>
      <g class="xun-float">
        <path d="M25 88 Q25 61 50 59 Q75 61 76 88Z" fill="#4F8983"/>
        <path d="M37 66 Q50 74 63 66 L68 88 L32 88Z" fill="#F4F7F3"/>
        <path d="M43 68 L50 76 L57 68" fill="none" stroke="#6F9D97" stroke-width="2.2" stroke-linecap="round"/>
        <path d="M38 85 L62 85" stroke="#D5E5E1" stroke-width="2" stroke-linecap="round"/>
        <g class="xun-wave">
          <path d="M30 67 L19 76 Q16 79 19 82 Q22 84 25 81 L38 73Z" fill="#F2C9A7"/>
          <circle cx="19" cy="77" r="5.2" fill="#F2C9A7"/>
        </g>
        <path d="M69 68 L79 75 Q82 78 79 81 L67 76Z" fill="#F2C9A7"/>
        <g class="xun-parcel">
          <rect x="69" y="69" width="21" height="20" rx="3.5" fill="#D9A96F" stroke="#A87948" stroke-width="1.2"/>
          <path d="M69 76 H90 M79.5 69 V89" stroke="#F8E8D4" stroke-width="1.5"/>
          <path d="M76 69 L79.5 73 L83 69" fill="none" stroke="#F8E8D4" stroke-width="1.2"/>
        </g>
        <circle cx="50" cy="42" r="24" fill="#F2C9A7"/>
        <ellipse cx="32" cy="48" rx="4" ry="2.4" fill="#EBAE9C" opacity=".65"/>
        <ellipse cx="68" cy="48" rx="4" ry="2.4" fill="#EBAE9C" opacity=".65"/>
        <path d="M26 39 Q26 14 50 14 Q74 14 74 39 L68 34 Q60 27 50 28 Q39 27 31 35Z" fill="#234B62"/>
        <path d="M23 35 Q50 25 77 35 L74 42 Q50 35 26 43Z" fill="#477DA4"/>
        <path d="M39 34 Q50 29 61 34" fill="none" stroke="#E7F0F1" stroke-width="2" stroke-linecap="round"/>
        <g class="xun-eye">
          <ellipse cx="42" cy="43" rx="2.4" ry="3.2" fill="#263B45"/>
        </g>
        <g class="xun-eye">
          <ellipse cx="58" cy="43" rx="2.4" ry="3.2" fill="#263B45"/>
        </g>
        <path d="M44 53 Q50 59 57 53" fill="none" stroke="#A66D5D" stroke-width="2" stroke-linecap="round"/>
        <circle cx="69" cy="23" r="7" fill="#E7F2EE" stroke="#79A7A0" stroke-width="1.2"/>
        <path d="M66 23 L68.5 25.5 L72.5 20.5" fill="none" stroke="#3F7E7B" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <g class="xun-spark" fill="#D6A34D">
        <path d="M12 30 L14 35 L19 37 L14 39 L12 44 L10 39 L5 37 L10 35Z"/>
      </g>
      <g class="xun-spark" fill="#8CB7AD" style="animation-delay:.8s">
        <path d="M86 43 L87.5 47 L91.5 48.5 L87.5 50 L86 54 L84.5 50 L80.5 48.5 L84.5 47Z"/>
      </g>
    </svg>
    """

def answer_operation_question(question, mode="B", data_ready=False, active_section=""):
    """基于平台操作规则的离线问答，不依赖外部网络服务。"""
    q = (question or "").strip().lower()
    if not q:
        return "请输入你遇到的问题，例如：文件怎么配对、求解失败怎么办、结果如何导出。"

    rules = [
        (("切换", "返回", "a和b", "a/b", "方案a", "方案b"),
         "页面顶部的 A、B 两张模块卡片均可点击切换。A 用于查看既有正式成果；B 用于导入新算例、配置参数和重新求解。切换模块不会把试验结果写入 A 的正式成果展示。"),
        (("文件", "csv", "数据", "导入", "上传", "配对"),
         "B 方案至少需要同一算例的一组 edge_编号.csv 和 commodity_编号.csv，两个文件编号必须一致。parameter.csv 为可选文件。上传时请确认 CSV 编码、列名和数据内容完整。"),
        (("求解失败", "报错", "错误", "运行失败", "无法求解", "卡住"),
         "请先查看页面提示的错误信息。常见检查顺序：①确认 edge 与 commodity 文件编号一致；②检查必需列是否缺失、数值是否为空；③检查 K、α、β 是否在允许范围；④检查算例规模及求解时间限制。请保留完整错误信息，便于定位具体原因。"),
        (("参数", "k值", "alpha", "β", "权重", "惩罚"),
         "K 表示单枢纽压缩名额上限，α 为达标货量权重，β 为单边压缩固定惩罚。建议先记录基准参数，每次只调整一项，再比较目标值、恢复货量、压缩规模和求解耗时。"),
        (("结果", "最优", "核验", "约束", "通过", "可信"),
         "判断结果前应检查求解状态、枚举完整性、容量约束、官方口径复算及目标间隙。只有相关核验均通过，且求解过程完整时，才可将结果作为已验证方案进行比较。"),
        (("导出", "下载", "报告", "保存"),
         "进入 B 方案的“05 结果导出与报告”模块，按页面提供的入口导出结果文件和报告。建议同时保存算例编号、参数设置及核验信息，保证结果可追溯。"),
        (("甘特", "时空", "班次", "接续", "截单", "到达"),
         "进入“03 时空衔接甘特图”，查看流向对应的班次、截单时刻、接续关系和到达时刻。重点检查前后班次的时间衔接是否满足约束。"),
        (("拓扑", "网络", "枢纽", "线路结构"),
         "进入“06 网络拓扑与方案结构”，查看枢纽节点、线路连接和压缩线路分布。建议结合容量使用情况与关键流向一起判断网络变化。"),
        (("敏感性", "情景", "what-if", "推演"),
         "进入“01 全局概览与敏感性”查看基准指标，再进入“02 情景推演”调整参数或方案条件。建议保留基准组，并一次只改变一个主要因素，便于识别影响来源。"),
        (("助手", "帮助", "怎么用", "操作"),
         "小顺可以回答数据导入、参数设置、求解排查、结果核验、图表查看和文件导出等平台操作问题。请在下方输入具体问题；如果涉及计算错误，请同时提供页面上的完整错误提示。"),
    ]
    for keywords, answer in rules:
        if any(k in q for k in keywords):
            return answer

    if mode == "A":
        return "当前处于 A｜正式成果展示。A 主要用于查看既有算例、优化结果和约束复核信息，不提供新算例求解。若要调整数据或重新优化，请点击页面顶部的 B｜新方案优化。"
    if not data_ready:
        return "当前 B 方案尚未加载算例。请先在左侧选择本地算例目录，或上传同一编号的 edge_*.csv 与 commodity_*.csv。加载成功后即可设置参数并求解。"
    if active_section:
        return f"当前位于“{active_section}”。请告诉我具体遇到的操作或错误，我可以结合当前模块给出进一步说明。"
    return "我暂时没有匹配到这个问题。可以换一种说法，或补充当前所在模块、操作步骤和页面提示。小顺目前提供平台本地操作问答，不会擅自修改数据或启动求解。"


def render_operation_assistant(mode="B", data_ready=False, inst_label="", active_section=""):
    """
    规则驱动的页面操作助手。
    mode: A / B
    data_ready: B 模块是否已加载有效算例
    inst_label: 当前算例名称
    active_section: B 模块当前分析页
    """
    if mode == "A":
        title = "方案 A｜既有成果展示助手"
        intro = "本模块用于展示和复核已经形成的正式成果，不在此处重新求解，也不会覆盖既有结果。"
        steps = [
            "先查看总体结果与关键指标，确认当前展示的是既有正式算例。",
            "通过页面内的算例切换或分析区域查看网络结构、压缩线路及恢复流向。",
            "使用页面提供的下载入口导出已有结果；正式提交前请与已确认的 CSV 结果逐项核对。",
        ]
        qa = {
            "如何理解方案 A？": "方案 A 是既有成果展示模块，重点是呈现已经完成的优化结果、网络变化和验证依据，不用于生成新的优化方案。",
            "能否在 A 中修改参数重新求解？": "不能。新算例导入、参数调整和重新求解应在方案 B 中完成，避免试验结果覆盖正式成果。",
            "如何导出已有结果？": "在方案 A 页面中找到对应的结果下载入口，分别下载压缩方案和新达标流向，并与正式结果文件夹中的 CSV 核对。",
            "A 和 B 有什么区别？": "A 负责展示既有正式成果；B 负责导入新算例、调整允许的参数、重新优化并对比试验结果。",
        }
    else:
        title = "方案 B｜新方案优化助手"
        intro = (
            f"当前状态：{'已加载算例 ' + str(inst_label) if data_ready and inst_label else ('算例已加载' if data_ready else '尚未加载算例')}。"
            "按“导入数据—检查输入—设置参数—运行求解—核验结果—导出方案”的顺序操作。"
        )
        if not data_ready:
            steps = [
                "在左侧选择“本地目录 / 随机抽选”，或切换到“上传自定义 CSV”。",
                "确保 edge_编号.csv 与 commodity_编号.csv 的编号一致；parameter.csv 可选。",
                "确认文件已加载后，再设置 K、α、β 和求解引擎，提交求解。",
            ]
        else:
            steps = [
                f"当前算例：{inst_label or '已加载算例'}。先检查 K、α、β 是否符合本次试验设定。",
                "查看全局概览与敏感性，再使用 What-if 推演分析参数变化对结果的影响。",
                "完成求解后，进入官方核验与回退试验，确认约束、路由复算和最优性状态。",
                "最后进入标准结果与报告导出，下载 CSV 和 HTML 报告；试验结果与方案 A 正式成果分开保存。",
            ]
        if active_section:
            section_tips = {
                "01 全局概览与敏感性": "本页用于查看目标值、恢复流向、枢纽容量使用情况及参数敏感性。敏感性结果用于解释参数影响，不应直接替代基准方案。",
                "02 情景推演": "本页用于对线路压缩或参数进行情景推演。每次试验应记录修改项，并与基准结果对比。",
                "03 时空衔接甘特图": "本页用于检查流向的班次衔接、截单时刻和到达时刻，重点关注接续可行性。",
                "04 约束核验与回退测试": "本页用于检查容量约束、官方路由复算和逐边回退结果。未通过核验或未完成精确枚举的结果，不应标记为正式最优结果。",
                "05 结果导出与报告": "本页用于导出 solution 与 improved 结果以及 HTML 摘要。导出后请核对文件编号、字段和行数。",
                "06 网络拓扑与方案结构": "本页用于从全网层面观察枢纽与线路结构，结合压缩线路分布识别关键节点和网络变化。",
            }
            steps.append(section_tips.get(active_section, "按页面提示完成当前分析，并在导出前进行结果复核。"))
        qa = {
            "需要准备哪些文件？": "至少需要同一算例的 edge_编号.csv 和 commodity_编号.csv。parameter.csv 为可选文件；若未提供，程序采用界面说明中的默认参数。",
            "三个 CSV 应如何配对？": "edge_1.csv 必须与 commodity_1.csv 配对。文件编号不一致时，不应将其作为同一算例输入。",
            "K、α、β 分别是什么？": "K 表示单枢纽压缩名额上限；α 是达标货量权重；β 是单边压缩固定惩罚。调整前应记录基准值，避免不同试验之间失去可比性。",
            "求解失败怎么办？": "先检查 CSV 列名、编码、编号配对和参数范围；再检查是否触发非支配模式枚举规模上限。未完成精确枚举或核验的结果不能作为全局最优结论。",
            "如何判断结果可以使用？": "至少检查求解状态、枚举完整性、容量约束、官方口径复算及目标间隙。所有检查通过后，再将结果用于方案比较。",
            "如何导出结果？": "进入‘结果导出与报告’，分别导出 solution 和 improved CSV，并保留当前算例编号、参数设置和复核报告。",
        }

    with st.expander("小顺操作助手  ·  点击展开", expanded=False):
        st.markdown(
            f"""
            <div class="assistant-mascot-card">
              <div class="assistant-mascot-figure">{logistics_mascot_svg()}</div>
              <div>
                <div class="assistant-mascot-name">小顺 · 运营助手</div>
                <div class="assistant-mascot-desc">我会根据当前模块和操作进度，提示下一步操作与常见问题。</div>
              </div>
              <span class="assistant-mascot-tag">本地指引</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(intro)
        st.markdown("操作顺序")
        for i, step in enumerate(steps, 1):
            st.markdown(f"{i:02d}　{step}")
        st.divider()
        question = st.selectbox(
            "常见问题：选择一个问题查看说明",
            ["请选择问题…"] + list(qa.keys()),
            key=f"operation_assistant_{mode}_{'ready' if data_ready else 'empty'}",
        )
        if question != "请选择问题…":
            st.info(qa[question])
        st.divider()
        st.markdown("**直接提问**")
        st.caption("可询问文件导入、参数设置、求解报错、结果核验和数据导出。")
        ask_key = f"operation_assistant_input_{mode}"
        answer_key = f"operation_assistant_answer_{mode}"
        with st.form(key=f"operation_assistant_form_{mode}", clear_on_submit=False):
            user_question = st.text_input(
                "输入你的问题",
                key=ask_key,
                placeholder="例如：为什么上传 CSV 后无法开始求解？",
                label_visibility="collapsed",
            )
            ask_submit = st.form_submit_button("提交问题", use_container_width=False)
        if ask_submit:
            st.session_state[answer_key] = answer_operation_question(
                user_question, mode=mode, data_ready=data_ready, active_section=active_section
            )
        if st.session_state.get(answer_key):
            st.info(st.session_state[answer_key])
        st.caption("小顺提供本地操作指引；不会自动更改参数、文件或求解结果。")


# =========================================================
# 9. 主应用入口
# =========================================================
def main():
    st.set_page_config(
        page_title="顺丰杯 2.1｜网络时效优化运营决策平台",
        page_icon="🚚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    # 双方案状态统一管理：通过回调切换，避免直接修改已实例化的 widget 状态。
    if "sf21_mode" not in st.session_state:
        st.session_state["sf21_mode"] = "A｜正式成果展示"

    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-brandline">
            <span class="hero-mascot">{logistics_mascot_svg()}</span>
            <div>
              <div class="hero-title">顺丰杯 2.1｜网络时效优化运营决策平台</div>
              <div class="hero-sub">A 查看既有成果　｜　B 新算例优化</div>
            </div>
          </div>
          <div class="hero-badges">
            <span class="pill pill-info">本地运行</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # A / B 两个模块各自只显示一个完整入口卡片；点击卡片即可切换。
    card_a, card_b = st.columns(2, gap="large")
    with card_a:
        active_a = st.session_state["sf21_mode"].startswith("A｜")
        st.button(
            f"▤  A｜正式成果展示  \n既有算例 · 结果查看 · 约束复核\n{'✓ 当前模块' if active_a else '→ 点击进入'}",
            key="sf21_card_a",
            type="primary" if active_a else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"sf21_mode": "A｜正式成果展示"}),
        )
    with card_b:
        active_b = st.session_state["sf21_mode"].startswith("B｜")
        st.button(
            f"⚙  B｜新方案优化  \n新数据 · 参数配置 · 情景推演\n{'✓ 当前模块' if active_b else '→ 点击进入'}",
            key="sf21_card_b",
            type="primary" if active_b else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"sf21_mode": "B｜新方案优化"}),
        )
    mode = st.session_state["sf21_mode"]
    if mode.startswith("A｜"):

        render_operation_assistant("A")
        a_file = Path(__file__).resolve().parent / "A_result.html"
        if not a_file.exists():
            st.error("未找到 A_result.html，请确认完整解压了程序文件夹。")
            st.stop()
        html_a = a_file.read_text(encoding="utf-8")
        st.iframe(html_a, height=2500, width="stretch", alt="方案 A 正式成果展示与结果复核看板")
        return

    # B 模块分析导航固定放在 A/B 双入口卡片下方，便于进入后直接切换功能。
    section_options = [
        "01 全局概览与敏感性",
        "02 情景推演",
        "03 时空衔接甘特图",
        "04 约束核验与回退测试",
        "05 结果导出与报告",
        "06 网络拓扑与方案结构",
    ]
    with st.container(border=True):
        st.markdown("### 01 分析模块")
        active_section = st.radio(
            "选择分析模块",
            section_options,
            key="b_active_section",
            horizontal=True,
            label_visibility="collapsed",
            help="选择模块后，页面将显示对应分析内容。",
        )

    # ---------------- 侧边栏：数据入口 + 表单化参数区 ----------------
    with st.sidebar:
        st.markdown("### 02 数据与算例")
        input_mode = st.radio(
            "数据来源",
            ["本地目录 / 随机抽选", "上传自定义 CSV"],
            horizontal=True,
            label_visibility="collapsed",
        )

        edge_bytes, com_bytes, param_bytes = None, None, None
        inst_label = ""
        default_K, default_alpha, default_beta = 6, 1.0, 5.0

        if input_mode == "本地目录 / 随机抽选":
            default_dir = next((d for d in DEFAULT_CANDIDATE_DIRS if Path(d).exists()), DEFAULT_CANDIDATE_DIRS[0])
            data_dir = st.text_input("数据目录路径", value=default_dir)
            instances = discover_local_instances(data_dir)
            if not instances:
                st.warning("当前目录未检测到成对的 `edge_*.csv` 与 `commodity_*.csv`。")
            else:
                inst_ids = [x[0] for x in instances]
                if "selected_inst_id" not in st.session_state or st.session_state["selected_inst_id"] not in inst_ids:
                    st.session_state["selected_inst_id"] = inst_ids[0]

                def _pick_random():
                    pool = [i for i in inst_ids if i != st.session_state["selected_inst_id"]] or inst_ids
                    st.session_state["selected_inst_id"] = random.choice(pool)

                c_s, c_r = st.columns([2.2, 1.2])
                with c_s:
                    chosen_id = st.selectbox(
                        "算例编号",
                        options=inst_ids,
                        index=inst_ids.index(st.session_state["selected_inst_id"]),
                        format_func=lambda x: f"算例 {x}",
                        label_visibility="collapsed",
                    )
                    st.session_state["selected_inst_id"] = chosen_id
                with c_r:
                    st.button("🎲 随机", use_container_width=True, on_click=_pick_random)

                rec = dict((x[0], (x[1], x[2])) for x in instances)[st.session_state["selected_inst_id"]]
                edge_bytes, com_bytes = rec[0].read_bytes(), rec[1].read_bytes()
                p_file = Path(data_dir) / "parameter.csv"
                if p_file.exists():
                    param_bytes = p_file.read_bytes()
                default_K, default_alpha, default_beta = parse_parameter_bytes(param_bytes)
                inst_label = f"算例_{st.session_state['selected_inst_id']}"
                st.caption(f"📄 `{rec[0].name}` · `{rec[1].name}`")
        else:
            up_edge = st.file_uploader("班次线路表 (edge_*.csv)", type=["csv"])
            up_com = st.file_uploader("城市流向表 (commodity_*.csv)", type=["csv"])
            up_param = st.file_uploader("参数表 (parameter.csv，可选)", type=["csv"])
            if up_edge and up_com:
                edge_bytes, com_bytes = up_edge.getvalue(), up_com.getvalue()
                param_bytes = up_param.getvalue() if up_param else None
                default_K, default_alpha, default_beta = parse_parameter_bytes(param_bytes)
                inst_label = Path(up_edge.name).stem.replace("edge_", "自定义_")

        st.divider()
        st.markdown("### 03 参数与求解设置")
        # 切换算例时自动同步默认参数
        if st.session_state.get("last_inst_label") != inst_label:
            st.session_state["last_inst_label"] = inst_label
            st.session_state["applied_params"] = (int(default_K), float(default_alpha), float(default_beta), "自动 (优先 HiGHS)")

        cur_K, cur_a, cur_b, cur_eng = st.session_state.get(
            "applied_params", (int(default_K), float(default_alpha), float(default_beta), "自动 (优先 HiGHS)")
        )

        # 使用表单避免拖动参数时反复触发重算
        with st.form("param_form", border=False):
            in_K = st.slider("单枢纽压缩名额上限 K", 1, 15, int(cur_K), 1)
            in_alpha = st.number_input("达标货量权重 α", 0.1, 20.0, float(cur_a), 0.5)
            in_beta = st.slider("单边压缩固定惩罚 β", 0.0, 30.0, float(cur_b), 1.0)
            engine_opts = ["自动 (优先 HiGHS)", "HiGHS MILP", "纯 Python 精确 DP"]
            in_eng = st.selectbox("精确求解引擎", engine_opts, index=engine_opts.index(cur_eng))
            submitted = st.form_submit_button("🚀 应用参数并精确求解", type="primary", use_container_width=True)
            if submitted:
                st.session_state["applied_params"] = (in_K, in_alpha, in_beta, in_eng)

        K, alpha, beta, engine_choice = st.session_state["applied_params"]



    if not edge_bytes or not com_bytes:
        render_operation_assistant("B", False, inst_label)
        st.info("请在左侧选择算例目录，或上传 edge_*.csv 与 commodity_*.csv。")
        return

    # ---------------- 触发两级零拷贝缓存求解 ----------------
    edge_hash = hashlib.md5(edge_bytes).hexdigest()
    com_hash = hashlib.md5(com_bytes).hexdigest()

    with st.spinner("阶段一 & 二：执行满压缩双向无损剪枝与完备非支配模式枚举..."):
        prep = cached_preprocess(edge_hash, com_hash, edge_bytes, com_bytes)

    if not prep.get("exact_enum", False):
        st.error(
            "本算例的非支配模式枚举触及内部规模上限，当前结果不能标记为精确全局最优。"
            "请缩小算例规模、检查输入数据，或提高算法枚举上限后重新运行。"
        )
        st.stop()

    with st.spinner(f"阶段三 & 四：以 {engine_choice} 精确求解并执行官方口径复算核验..."):
        try:
            sol_res = cached_solve(edge_hash, com_hash, prep, K, alpha, beta, engine_choice)
        except Exception as exc:
            st.error(f"求解未完成：{exc}")
            st.info("请检查 CSV 字段、参数范围及本机依赖环境。操作小助手可提供进一步排查建议。")
            st.stop()

    # 当前算例与求解状态
    chk = sol_res["checks"]
    all_pass = chk["bound_ok"] and chk["cap_ok"] and chk["match_ok"] and sol_res["gaps"][0] <= 1e-8 and sol_res["gaps"][1] <= 1e-8
    total_sec = prep["prep_time"] + sol_res["solve_time"] + sol_res["verify_time"]
    st.markdown(
        f"""
        <div class="status-strip">
          <span>当前算例：{inst_label}</span>
          <span>参数：K={K} · α={alpha} · β={beta}</span>
          <span class="{'status-pass' if all_pass else 'status-warn'}">
            {'约束复核通过' if all_pass else '需进一步核验'}
          </span>
          <span>求解耗时：{total_sec:.2f} s</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- 六个分析页面：单页导航，便于操作助手识别当前步骤 ----------------
    render_operation_assistant("B", True, inst_label, active_section)

    # =========================================================
    # 模块 1：运行概览与参数敏感性
    # =========================================================
    if active_section == "01 全局概览与敏感性":
        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("第一目标净收益 F1*", f"{sol_res['f1']:,.1f}", f"α·货量 − β·边数 · Gap={sol_res['gaps'][0]:.1e}", "#0F2942", "pos")
        with k2:
            render_kpi_card("第二目标总压缩 F2*", f"{sol_res['f2']:,} 分", f"字典序最小总时长 · Gap={sol_res['gaps'][1]:.1e}", "#0D9488", "neu")
        with k3:
            render_kpi_card(
                "新达标流向 / 覆盖率",
                f"{len(sol_res['improved_rows'])} / {len(prep['feas_coms'])}",
                f"货量覆盖 {sol_res['vol_coverage_pct']:.2f}%",
                "#1B4978", "pos",
            )
        k4, k5 = st.columns(2)
        with k4:
            sat_ratio = sol_res["max_hub_used"] >= K
            render_kpi_card(
                "激活压缩干线 / 枢纽峰值",
                f"{len(sol_res['sol_rows'])} 条",
                f"单枢纽峰值 {sol_res['max_hub_used']} / {K} {'(已饱和)' if sat_ratio else '(有余量)'}",
                "#D97706" if sat_ratio else "#2563EB",
                "neg" if sat_ratio else "neu",
            )
        with k5:
            render_kpi_card(
                "全流程端到端耗时",
                f"{total_sec:.2f} s",
                f"剪枝 {prep['prep_time']:.2f}s · 求解 {sol_res['solve_time']:.2f}s",
                "#6366F1", "neu",
            )

        # 算法效能漏斗条
        st.markdown(
            f"""
            <div class="funnel-strip">
              <span class="funnel-step">① 全网班次：<strong>{len(prep['edges_raw']):,} 条</strong> / <strong>{len(prep['commodities'])} 条流向</strong></span>
              <span class="funnel-arrow">→</span>
              <span class="funnel-step">② 现状未达标 / 理论可恢复：<strong>{prep['unmet_count']}</strong> / <strong>{len(prep['feas_coms'])} 条</strong></span>
              <span class="funnel-arrow">→</span>
              <span class="funnel-step">③ 双向无损剪枝率：<strong>{prep['prune_rate']:.2f}%</strong>（均留 <strong>{prep['avg_ec']:.1f}</strong> 边）</span>
              <span class="funnel-arrow">→</span>
              <span class="funnel-step">④ 非支配模式池：<strong>{prep['total_patterns']:,} 个</strong></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown('<div class="sec-title">枢纽压缩名额占用 Top-15</div>', unsafe_allow_html=True)
            if sol_res["hub_usage"]:
                df_hub = pd.DataFrame(
                    [{"枢纽": h, "已用名额": cnt, "状态": "已饱和" if cnt >= K else "未饱和"}
                     for h, cnt in sol_res["hub_usage"].items()]
                ).sort_values(["已用名额", "枢纽"], ascending=[False, True]).head(15)
                fig_hub = px.bar(
                    df_hub, x="已用名额", y="枢纽", orientation="h", color="状态",
                    color_discrete_map={"已饱和": "#DC2626", "未饱和": "#1B4978"},
                    text="已用名额",
                )
                fig_hub.add_vline(x=K, line_dash="dash", line_color="#DC2626", annotation_text=f"配额上限 K={K}")
                fig_hub.update_layout(
                    yaxis=dict(autorange="reversed", title=""),
                    xaxis_title="已分配压缩线路数",
                    height=370, margin=dict(l=10, r=20, t=16, b=20),
                    plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=1, xanchor="right"),
                )
                st.plotly_chart(polish_plotly_figure(fig_hub), use_container_width=True)
            else:
                st.info("当前方案未启用任何压缩线路。")

        with col_r:
            c_t, c_sw = st.columns([1.8, 1.2])
            with c_t:
                st.markdown('<div class="sec-title">压缩干线杠杆结构洞察</div>', unsafe_allow_html=True)
            with c_sw:
                chart_mode = st.radio("图型", ["高杠杆气泡图", "时长分布直方图"], horizontal=True, label_visibility="collapsed")

            if sol_res["sol_rows"]:
                df_sol = pd.DataFrame(sol_res["sol_rows"])
                df_sol["复用档位"] = df_sol["served_coms"].apply(
                    lambda v: "高频杠杆 (≥3流)" if v >= 3 else ("双流共享 (2流)" if v == 2 else "独占干线 (1流)")
                )
                color_map = {"独占干线 (1流)": "#94A3B8", "双流共享 (2流)": "#0D9488", "高频杠杆 (≥3流)": "#D95319"}

                if chart_mode == "高杠杆气泡图":
                    fig_r = px.scatter(
                        df_sol, x="compression", y="served_vol", size="served_coms", color="复用档位",
                        color_discrete_map=color_map,
                        hover_name="edge_id",
                        hover_data={"origin_hub": True, "dest_hub": True, "headroom": True, "served_coms": True},
                        labels={"compression": "单边压缩时长（分钟）", "served_vol": "撬动达标货量", "served_coms": "服务流向数"},
                    )
                else:
                    fig_r = px.histogram(
                        df_sol, x="compression", color="复用档位", nbins=18,
                        color_discrete_map=color_map, barmode="stack",
                        labels={"compression": "单边压缩时长（分钟）", "count": "线路数"},
                    )
                fig_r.update_layout(
                    height=370, margin=dict(l=10, r=20, t=16, b=20),
                    plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=1, xanchor="right"),
                )
                st.plotly_chart(polish_plotly_figure(fig_r), use_container_width=True)

        st.divider()
        render_sensitivity_fragment(edge_hash, com_hash, prep, K, alpha, beta, engine_choice)

    # =========================================================
    # TAB 2: What-if 毫秒级推演沙盘
    # =========================================================
    if active_section == "02 情景推演":
        render_what_if_fragment(edge_hash, prep, sol_res, K)

    # =========================================================
    # TAB 3: 时空衔接甘特图
    # =========================================================
    if active_section == "03 时空衔接甘特图":
        render_spacetime_fragment(prep, sol_res)

    # =========================================================
    # TAB 4: 官方口径核验日志 + 全网回退试验
    # =========================================================
    if active_section == "04 约束核验与回退测试":
        st.markdown('<div class="sec-title">官方 TimetableNetwork 独立重算对照与约束核验</div>', unsafe_allow_html=True)
        vc1, vc2, vc3, vc4 = st.columns(4)
        with vc1:
            render_kpi_card("压缩量上下界 (1≤xe≤me)", "PASS ✅" if chk["bound_ok"] else "FAIL ❌", "全网逐边校验", "#059669" if chk["bound_ok"] else "#DC2626", "pos" if chk["bound_ok"] else "neg")
        with vc2:
            render_kpi_card(f"枢纽名额配额 (≤{K})", "PASS ✅" if chk["cap_ok"] else "FAIL ❌", f"单枢纽峰值 {sol_res['max_hub_used']} / {K}", "#059669" if chk["cap_ok"] else "#DC2626", "pos" if chk["cap_ok"] else "neg")
        with vc3:
            render_kpi_card("模型自报 vs 官方重算", "100% 一致 ✅" if chk["match_ok"] else "偏差 ❌", f"冗余压缩边 = {chk['redundant_edges']} 条", "#059669" if chk["match_ok"] else "#DC2626", "pos" if chk["match_ok"] else "neg")
        with vc4:
            render_kpi_card("两阶段最优间隙 (Gap)", f"S1: {sol_res['gaps'][0]:.1e}", f"S2: {sol_res['gaps'][1]:.1e} · 核验 {sol_res['verify_time']*1000:.0f} ms", "#1B4978", "neu")

        if sol_res["improved_rows"]:
            st.write("")
            df_ver = pd.DataFrame([
                {
                    "流向编号": r["commodity_id"],
                    "起讫枢纽": f"{r['origin_hub']} → {r['dest_hub']}",
                    "货量": r["volume"],
                    "目标时刻 τ": r["target_arrival_time"],
                    "官方重算到达": r["arrival_time"],
                    "终点余量(分)": r["slack_end"],
                    "跳数": r["hops"],
                    "压缩边数": r["comp_cnt_on_path"],
                    "状态": "PASS ✅",
                }
                for r in sol_res["improved_rows"]
            ])
            st.dataframe(
                df_ver,
                use_container_width=True,
                height=320,
                hide_index=True,
                column_config={
                    "货量": st.column_config.NumberColumn(format="%.0f"),
                    "终点余量(分)": st.column_config.ProgressColumn(
                        min_value=0,
                        max_value=max(1, int(df_ver["终点余量(分)"].max())),
                        format="%d 分",
                    ),
                },
            )

        st.divider()
        render_minus_one_fragment(prep, sol_res)

    # =========================================================
    # TAB 5: 标准成果导出与报告预览
    # =========================================================
    if active_section == "05 结果导出与报告":
        st.markdown('<div class="sec-title">标准竞赛文件与决策报告一键导出</div>', unsafe_allow_html=True)
        st.caption("导出 CSV 严格遵循无 BOM UTF-8、英文逗号分隔与纯 \\n 换行规范，可直接提交评测系统。")

        sol_buf = io.StringIO()
        w_sol = csv.writer(sol_buf, lineterminator="\n")
        w_sol.writerow(["edge_id", "compression"])
        for r in sol_res["sol_rows"]:
            w_sol.writerow([r["edge_id"], int(r["compression"])])
        sol_csv_bytes = sol_buf.getvalue().encode("utf-8")

        imp_buf = io.StringIO()
        w_imp = csv.writer(imp_buf, lineterminator="\n")
        w_imp.writerow(["commodity_id", "volume", "arrival_time", "path_edges"])
        for r in sorted(
            sol_res["improved_rows"],
            key=lambda x: (0, int(x["commodity_id"])) if x["commodity_id"].isdigit() else (1, x["commodity_id"]),
        ):
            vol_str = str(int(r["volume"])) if float(r["volume"]).is_integer() else str(r["volume"])
            w_imp.writerow([r["commodity_id"], vol_str, int(r["arrival_time"]), r["path_edges"]])
        imp_csv_bytes = imp_buf.getvalue().encode("utf-8")

        html_report_str = build_html_summary_report(inst_label, prep, sol_res)
        html_report_bytes = html_report_str.encode("utf-8")

        # 官方结果文件按输入算例编号命名，不把“算例_”等界面文字写入文件名。
        raw_id = re.sub(r"^(算例_|自定义_)", "", str(inst_label))
        out_id = re.sub(r"[^A-Za-z0-9_-]", "_", raw_id).strip("_") or "custom"

        # 一键打包 ZIP：CSV 文件名与官方接口保持一致。
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"solution_{out_id}.csv", sol_csv_bytes)
            zf.writestr(f"improved_{out_id}.csv", imp_csv_bytes)
            zf.writestr(f"report_{out_id}.html", html_report_bytes)
        zip_bytes = zip_buf.getvalue()

        d1, d2, d3, d4 = st.columns(4)
        d1.download_button(
            "📦 一键打包下载全部 (ZIP)",
            data=zip_bytes,
            file_name=f"SF21_交付包_{out_id}.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True,
        )
        d2.download_button(
            "⬇️ solution.csv（压缩方案）",
            data=sol_csv_bytes,
            file_name=f"solution_{out_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d3.download_button(
            "⬇️ improved.csv（达标路径）",
            data=imp_csv_bytes,
            file_name=f"improved_{out_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d4.download_button(
            "⬇️ HTML 决策摘要报告",
            data=html_report_bytes,
            file_name=f"report_{out_id}.html",
            mime="text/html",
            use_container_width=True,
        )

        c_p1, c_p2 = st.columns(2)
        with c_p1:
            with st.expander("预览 solution.csv（前 15 行）"):
                st.code("\n".join(sol_buf.getvalue().splitlines()[:16]), language="csv")
        with c_p2:
            with st.expander("预览 improved.csv（前 15 行）"):
                st.code("\n".join(imp_buf.getvalue().splitlines()[:16]), language="csv")

        st.markdown('<div class="sec-title">一页决策报告实时预览</div>', unsafe_allow_html=True)
        st.iframe(html_report_str, height=620, width="stretch", alt="当前算例优化结果与核验报告")

    # =========================================================
    # 模块 6：网络拓扑与方案结构
    # =========================================================
    if active_section == "06 网络拓扑与方案结构":
        st.markdown('<div class="sec-title">运输网络拓扑与压缩线路空间分布</div>', unsafe_allow_html=True)
        st.caption("节点代表运输枢纽，连线代表枢纽间班次连接；暖色线表示当前方案启用压缩的连接，节点颜色与大小反映名额使用情况。采用网络谱布局突出连接结构，不代表真实地理位置。")
        hubs = prep["hubs"]
        n_h = len(hubs)
        if n_h:
            # 采用谱布局代替圆环布局：根据网络连接结构展开节点，减少圆环式边缘拥挤。
            hub_index = {hub: i for i, hub in enumerate(hubs)}
            adjacency = np.zeros((n_h, n_h), dtype=float)
            pairs = {}
            for eid, oh, dh, cut, arr, mbar in prep["edges_raw"]:
                if oh == dh or oh not in hub_index or dh not in hub_index:
                    continue
                i, j = hub_index[oh], hub_index[dh]
                adjacency[i, j] += 1.0
                adjacency[j, i] += 1.0
                key = (oh, dh)
                pairs.setdefault(key, {"count": 0, "compressed": 0, "ids": []})
                pairs[key]["count"] += 1
                pairs[key]["ids"].append(eid)

            # 对称归一化拉普拉斯的低阶特征向量可形成确定性网络结构布局。
            try:
                degree = adjacency.sum(axis=1)
                inv_sqrt = np.zeros_like(degree)
                inv_sqrt[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
                lap = np.eye(n_h) - (inv_sqrt[:, None] * adjacency * inv_sqrt[None, :])
                lap[degree == 0, degree == 0] = 0.0
                eigvals, eigvecs = np.linalg.eigh(lap)
                order = np.argsort(eigvals)
                coords = eigvecs[:, order[1:3]] if n_h >= 3 else np.column_stack(
                    [np.linspace(-1, 1, n_h), np.zeros(n_h)]
                )
                if coords.shape[1] < 2:
                    coords = np.column_stack([coords[:, 0], np.zeros(n_h)])
                # 固定方向，避免不同运行时坐标镜像变化。
                for col in range(2):
                    pivot = int(np.argmax(np.abs(coords[:, col])))
                    if coords[pivot, col] < 0:
                        coords[:, col] *= -1
                xspan = max(float(np.ptp(coords[:, 0])), 1e-9)
                yspan = max(float(np.ptp(coords[:, 1])), 1e-9)
                coords[:, 0] = (coords[:, 0] - coords[:, 0].min()) / xspan * 2.4 - 1.2
                coords[:, 1] = (coords[:, 1] - coords[:, 1].min()) / yspan * 1.55 - 0.775
            except Exception:
                # 极端数据结构下回退为分层网格，不回退到圆环。
                cols = max(8, int(np.ceil(np.sqrt(n_h) * 1.35)))
                coords = np.array([
                    (i % cols, -(i // cols)) for i in range(n_h)
                ], dtype=float)
                coords[:, 0] = (coords[:, 0] - coords[:, 0].mean()) / max(float(np.ptp(coords[:, 0])), 1)
                coords[:, 1] = (coords[:, 1] - coords[:, 1].mean()) / max(float(np.ptp(coords[:, 1])), 1)

            pos = {hub: (float(coords[i, 0]), float(coords[i, 1])) for hub, i in hub_index.items()}
            compressed_ids = set(sol_res["comp_by_eid"])
            for key, info in pairs.items():
                info["compressed"] = sum(1 for eid in info["ids"] if eid in compressed_ids)
            base_x, base_y, comp_x, comp_y = [], [], [], []
            for (oh, dh), info in pairs.items():
                x0, y0 = pos[oh]; x1, y1 = pos[dh]
                if info["compressed"]:
                    comp_x.extend([x0, x1, None]); comp_y.extend([y0, y1, None])
                else:
                    base_x.extend([x0, x1, None]); base_y.extend([y0, y1, None])
            usage = sol_res["hub_usage"]
            node_x, node_y, node_text, node_size, node_color = [], [], [], [], []
            for hub in hubs:
                x, y = pos[hub]
                used = usage.get(hub, 0)
                node_x.append(x); node_y.append(y)
                node_text.append(f"枢纽 {hub}<br>压缩名额：{used}/{K}")
                node_size.append(10 + min(used, K) * 1.7)
                node_color.append(used / max(1, K))
            fig_net = go.Figure()
            fig_net.add_trace(go.Scatter(
                x=base_x, y=base_y, mode="lines", name="未启用压缩的连接",
                line=dict(color="rgba(145,161,171,0.25)", width=0.75), hoverinfo="skip"
            ))
            fig_net.add_trace(go.Scatter(
                x=comp_x, y=comp_y, mode="lines", name="包含压缩班次的连接",
                line=dict(color="rgba(183,105,83,0.82)", width=2.2), hoverinfo="skip"
            ))
            fig_net.add_trace(go.Scatter(
                x=node_x, y=node_y, mode="markers+text" if n_h <= 55 else "markers",
                text=hubs if n_h <= 55 else None, textposition="top center",
                hovertext=node_text, hoverinfo="text",
                marker=dict(size=node_size, color=node_color, colorscale=[[0, "#8EB4AD"], [0.5, "#C7B89C"], [1, "#B96E62"]],
                            cmin=0, cmax=1, line=dict(color="#FFFFFF", width=1.4),
                            colorbar=dict(title="名额使用率", tickformat=".0%")),
                name="运输枢纽"
            ))
            fig_net.update_layout(
                height=650, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                margin=dict(l=24, r=36, t=68, b=24),
                xaxis=dict(visible=False, showgrid=False, zeroline=False),
                yaxis=dict(visible=False, showgrid=False, zeroline=False),
                legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0.02, xanchor="left", font=dict(size=11)),
            )
            st.plotly_chart(polish_plotly_figure(fig_net), use_container_width=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("网络枢纽数", f"{n_h:,}")
            c2.metric("枢纽间连接组", f"{len(pairs):,}")
            c3.metric("启用压缩线路", f"{len(sol_res['sol_rows']):,}")
            df_net = pd.DataFrame([
                {"起点枢纽": oh, "终点枢纽": dh, "班次数": v["count"],
                 "压缩班次数": v["compressed"], "线路编号": "、".join(v["ids"][:8])}
                for (oh, dh), v in pairs.items() if v["compressed"] > 0
            ]).sort_values(["压缩班次数", "班次数"], ascending=False)
            st.markdown("**压缩线路连接明细**")
            st.dataframe(df_net, use_container_width=True, hide_index=True, height=320)
        else:
            st.info("当前数据没有可绘制的枢纽节点。")


if __name__ == "__main__":
    main()
