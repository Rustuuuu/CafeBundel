"""Konstruksi FP-Tree (header table, node-link, conditional pattern base) dan visualisasinya."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import plotly.graph_objects as go

from .styles import COLORWAY, PALETTE


@dataclass
class Node:
    item: str | None
    count: int = 0
    parent: "Node | None" = None
    children: dict = field(default_factory=dict)
    uid: int = 0

    def path(self) -> list[str]:
        p, n = [], self
        while n is not None and n.item is not None:
            p.append(n.item)
            n = n.parent
        return p[::-1]


@dataclass
class FPTree:
    root: Node
    header: dict          # item -> list[Node]  (node-link)
    order: list[str]      # urutan item (support menurun)
    item_count: dict
    n_nodes: int


def build_fp_tree(basket: pd.DataFrame, min_support: float) -> FPTree:
    n = len(basket)
    counts = basket.sum()
    min_count = max(1, int(-(-min_support * n // 1)))  # ceil
    freq = counts[counts >= min_count].sort_values(ascending=False, kind="stable")
    order = sorted(freq.index, key=lambda i: (-int(freq[i]), i))
    rank = {it: r for r, it in enumerate(order)}
    root = Node(None, uid=0)
    header: dict[str, list[Node]] = {i: [] for i in order}
    uid = 0
    cols = list(basket.columns)
    arr = basket.to_numpy()
    for row in arr:
        items = [cols[j] for j in row.nonzero()[0] if cols[j] in rank]
        items.sort(key=lambda i: rank[i])
        node = root
        for it in items:
            child = node.children.get(it)
            if child is None:
                uid += 1
                child = Node(it, 0, node, {}, uid)
                node.children[it] = child
                header[it].append(child)
            child.count += 1
            node = child
    return FPTree(root, header, order, {i: int(freq[i]) for i in order}, uid)


def walk(node: Node, min_node_count: int, max_depth: int, depth: int = 0):
    for ch in sorted(node.children.values(), key=lambda c: (-c.count, c.item)):
        if ch.count >= min_node_count and depth < max_depth:
            yield ch, depth + 1
            yield from walk(ch, min_node_count, max_depth, depth + 1)


def count_nodes(tree: FPTree, min_node_count: int, max_depth: int) -> int:
    return sum(1 for _ in walk(tree.root, min_node_count, max_depth))


def default_threshold(tree: FPTree, max_depth: int, target: int = 45) -> int:
    """Ambang count terkecil agar jumlah node yang tampil <= target (supaya diagram terbaca)."""
    for t in range(2, 61):
        if count_nodes(tree, t, max_depth) <= target:
            return t
    return 60


def tree_figure(tree: FPTree, min_node_count: int = 5, max_depth: int = 4) -> tuple[go.Figure, int]:
    """Node-link diagram FP-Tree horizontal (root di kiri, kedalaman ke kanan)."""
    pos: dict[int, tuple[float, float]] = {}
    counter = [0.0]

    def layout(node: Node, depth: int) -> float:
        kids = [c for c in sorted(node.children.values(), key=lambda c: (-c.count, c.item))
                if c.count >= min_node_count and depth < max_depth]
        if not kids:
            y = counter[0]
            counter[0] += 1
        else:
            ys = [layout(c, depth + 1) for c in kids]
            y = sum(ys) / len(ys)
        pos[node.uid] = (float(depth), -y)
        return y

    layout(tree.root, 0)
    shown = [(n, d) for n, d in walk(tree.root, min_node_count, max_depth)]
    colors = {it: COLORWAY[i % len(COLORWAY)] for i, it in enumerate(tree.order)}

    ex, ey = [], []
    for n, _ in shown:
        p = n.parent
        ex += [pos[p.uid][0], pos[n.uid][0], None]
        ey += [pos[p.uid][1], pos[n.uid][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#CBD5E1", width=1.3), hoverinfo="skip"))
    maxc = max([n.count for n, _ in shown] + [1])
    fig.add_trace(go.Scatter(
        x=[pos[n.uid][0] for n, _ in shown], y=[pos[n.uid][1] for n, _ in shown], mode="markers+text",
        text=[f"{n.item} ({n.count})" for n, _ in shown], textposition="top right", textfont=dict(size=10),
        marker=dict(size=[9 + 16 * (n.count / maxc) ** 0.5 for n, _ in shown],
                    color=[colors[n.item] for n, _ in shown], line=dict(color="white", width=1.5)),
        hovertext=[f"<b>{n.item}</b><br>Count: {n.count}<br>Jalur: {' → '.join(n.path())}" for n, _ in shown],
        hoverinfo="text", showlegend=False))
    fig.add_trace(go.Scatter(x=[0], y=[pos[0][1]], mode="markers+text", text=["null"], textposition="middle left",
                             marker=dict(size=22, color=PALETTE["navy"], line=dict(color="white", width=2)),
                             hoverinfo="skip", showlegend=False))
    leaves = max(counter[0], 1)
    fig.update_xaxes(visible=False, range=[-0.6, max_depth + 1.9])
    fig.update_yaxes(visible=False)
    fig.update_layout(height=int(max(480, min(1500, 26 * leaves + 90))))
    return fig, len(shown)


def icicle_figure(tree: FPTree, min_node_count: int = 5, max_depth: int = 4) -> go.Figure:
    ids, labels, parents = ["root"], ["null (root)"], [""]
    values = [sum(c.count for c in tree.root.children.values())]
    cmap = {it: COLORWAY[i % len(COLORWAY)] for i, it in enumerate(tree.order)}
    cols = ["#E2E8F0"]
    for n, _ in walk(tree.root, min_node_count, max_depth):
        ids.append(str(n.uid))
        labels.append(f"{n.item} ({n.count})")
        parents.append("root" if n.parent.item is None else str(n.parent.uid))
        values.append(n.count)
        cols.append(cmap[n.item])
    return go.Figure(go.Icicle(ids=ids, labels=labels, parents=parents, values=values, branchvalues="remainder",
                               marker=dict(colors=cols), tiling=dict(orientation="v"), textfont=dict(size=11)))


def header_table(tree: FPTree) -> pd.DataFrame:
    return pd.DataFrame([{"Item": i, "Support Count": tree.item_count[i], "Jumlah Node (node-link)": len(tree.header[i])}
                         for i in tree.order])


def conditional_pattern_base(tree: FPTree, item: str) -> pd.DataFrame:
    """Prefix paths + count untuk sebuah item (langkah inti FP-Growth)."""
    rows = []
    for node in tree.header.get(item, []):
        prefix = node.path()[:-1]
        if prefix:
            rows.append({"Prefix Path": " → ".join(prefix), "Count": node.count})
    if not rows:
        return pd.DataFrame(columns=["Prefix Path", "Count"])
    return pd.DataFrame(rows).groupby("Prefix Path", as_index=False)["Count"].sum() \
        .sort_values("Count", ascending=False).reset_index(drop=True)
