"""Charts and a summary table, drawn from the JSON written by ``evaluate`` and ``tune``.

Run:  python -m hybridsearch.charts
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
BLUE_RAMP = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

SHORT = {
    "vector": "Vector only",
    "bm25": "BM25 only",
    "hybrid": "Hybrid, plain RRF",
    "hybrid_tuned": "Hybrid, tuned RRF",
    "vector_rerank50": "Vector + rerank 50",
    "hybrid_rerank20": "Hybrid + rerank 20",
    "hybrid_rerank50": "Hybrid + rerank 50",
}
CATEGORY_TITLES = {
    "code": "Exact codes",
    "rare": "Rare terms and names",
    "paraphrase": "Paraphrased questions",
    "mixed": "Code plus description",
}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _clean(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def accuracy_vs_latency(report: dict, out: Path) -> None:
    """Two panels sharing the latency axis: recall@5 and MRR@5 against median latency.

    The baseline is drawn in gray and everything else in one hue, because the reader's
    question is "how far from the baseline, at what cost", not "which dot is which".
    Every point is labeled directly. Setups that land on the same spot share one label
    stack, placed so that no two labels overlap.
    """
    setups = report["setups"]
    n = report["meta"]["questions"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharex=True)
    panels = [
        ("recall_at_5", f"Recall@5 (share of {n} questions)"),
        ("mrr_at_5", "MRR@5"),
    ]
    line_height = 12.5  # points, for a 9 pt label
    same_y = 0.004      # metric values closer than this count as the same row
    for ax, (metric, ylabel) in zip(axes, panels):
        ax.set_xscale("log")
        xs = [s["latency_ms"]["p50"] for s in setups.values()]
        ax.set_xlim(min(xs) / 2.5, max(xs) * 5)
        values = [s[metric] for s in setups.values()]
        ax.set_ylim(max(0.0, min(values) - 0.10), min(1.0, max(values) + 0.10))
        ax.set_xlabel("Median latency per query, ms (log scale)")
        ax.set_ylabel(ylabel)
        _clean(ax)

        # Setups with the same score and practically the same latency share one marker.
        groups: list[dict] = []
        for key in sorted(setups, key=lambda k: setups[k]["latency_ms"]["p50"]):
            x, y = setups[key]["latency_ms"]["p50"], setups[key][metric]
            for group in groups:
                if abs(group["y"] - y) < same_y and max(x, group["x"]) / min(x, group["x"]) < 1.15:
                    group["keys"].append(key)
                    break
            else:
                groups.append({"x": x, "y": y, "keys": [key]})

        # Rows of groups at the same height: one group labels to the right, several
        # spread their labels left, above and below so each sits next to its own marker.
        rows: list[list[dict]] = []
        for group in sorted(groups, key=lambda g: -g["y"]):
            if rows and abs(rows[-1][0]["y"] - group["y"]) < same_y:
                rows[-1].append(group)
            else:
                rows.append([group])
        sides = ["left", "above", "below", "above"]
        for row in rows:
            row.sort(key=lambda g: g["x"])
            for index, group in enumerate(row):
                group["side"] = "right" if len(row) == 1 else sides[index % len(sides)]
                group["nudge"] = 0.0

        fig.canvas.draw()
        to_points = 72.0 / fig.dpi

        def height(group: dict) -> float:
            return ax.transData.transform((1, group["y"]))[1] * to_points

        # A right-hand label that would run into a slower row's labels flips to the left.
        for group in groups:
            if group["side"] != "right":
                continue
            reach = line_height * (len(group["keys"]) + 1) / 2 + 4
            if any(
                other["x"] > group["x"] and other["side"] != "right"
                and abs(height(other) - height(group)) < reach
                for other in groups
            ):
                group["side"] = "left"

        # Right-hand labels of neighboring rows are pushed apart until they clear.
        right = sorted((g for g in groups if g["side"] == "right"), key=lambda g: g["y"])
        for lower, upper in zip(right, right[1:]):
            if max(lower["x"], upper["x"]) / min(lower["x"], upper["x"]) > 3:
                continue
            gap = (ax.transData.transform((1, upper["y"]))[1] - ax.transData.transform((1, lower["y"]))[1]) * to_points
            needed = line_height * (len(lower["keys"]) + len(upper["keys"])) / 2
            if gap + upper["nudge"] - lower["nudge"] < needed:
                shift = (needed - gap - upper["nudge"] + lower["nudge"]) / 2
                lower["nudge"] -= shift
                upper["nudge"] += shift

        for group in groups:
            baseline_only = group["keys"] == ["vector"]
            ax.scatter(
                [group["x"]], [group["y"]], s=90, color=MUTED if baseline_only else BLUE,
                edgecolors=SURFACE, linewidths=2, zorder=4 if baseline_only else 3,
            )
            first = setups[group["keys"][0]]
            value = f"{first['hits']}/{n}" if metric == "recall_at_5" else f"{group['y']:.3f}"
            names = [SHORT.get(key, key) + (" (baseline)" if key == "vector" else "") for key in group["keys"]]
            text = "\n".join(names[:-1] + [f"{names[-1]}  {value}"])
            offset, ha, va = {
                "right": ((10, group["nudge"]), "left", "center"),
                "left": ((-10, 0), "right", "center"),
                "above": ((0, 9), "center", "bottom"),
                "below": ((0, -9), "center", "top"),
            }[group["side"]]
            ax.annotate(
                text, (group["x"], group["y"]), xytext=offset, textcoords="offset points",
                ha=ha, va=va, fontsize=9, linespacing=1.25,
                color=INK_SECONDARY if baseline_only else INK,
            )
    axes[0].set_title("Accuracy gained against latency paid", loc="left", fontsize=13, pad=14)
    fig.text(
        0.008, 0.012,
        f"{n} test questions, {report['meta']['passages']} passages, CPU only, on a machine shared with other work. "
        f"Latency: median of {next(iter(setups.values()))['latency_ms']['samples']} timed queries per setup after warm-up.",
        fontsize=8.5, color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def recall_by_category(report: dict, out: Path) -> None:
    """Small multiples: one panel per question type, one bar per setup, one hue."""
    setups = report["setups"]
    keys = list(setups)
    categories = [c for c in CATEGORY_TITLES if c in next(iter(setups.values()))["by_category"]]
    fig, axes = plt.subplots(1, len(categories), figsize=(13, 4.4), sharey=True)
    positions = list(range(len(keys)))[::-1]
    for ax, category in zip(axes, categories):
        for position, key in zip(positions, keys):
            cell = setups[key]["by_category"][category]
            color = MUTED if key == "vector" else BLUE
            ax.barh(position, cell["recall_at_5"], height=0.56, color=color)
            ax.text(
                cell["recall_at_5"] + 0.025, position, f"{cell['hits']}/{cell['n']}",
                va="center", fontsize=9, color=INK_SECONDARY,
            )
        ax.set_xlim(0, 1.22)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "50%", "100%"])
        ax.set_title(CATEGORY_TITLES[category], loc="left", fontsize=10.5, pad=8)
        _clean(ax, "x")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([SHORT.get(key, key) for key in keys])
    fig.suptitle(
        "Recall@5 by question type: where each setup wins",
        x=0.008, ha="left", fontsize=13, color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def tuning_heatmap(tuning: dict, out: Path) -> None:
    """MRR@5 on the dev set for every fusion setting tried. One hue, darker is better."""
    weights = sorted({c["vector_weight"] for c in tuning["grid"]})
    ks = sorted({c["rrf_k"] for c in tuning["grid"]})
    value = {(c["vector_weight"], c["rrf_k"]): c["mrr_at_5"] for c in tuning["grid"]}
    matrix = [[value[(w, k)] for w in weights] for k in ks]
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    image = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(weights)))
    ax.set_xticklabels([f"{w:.1f}" for w in weights])
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([str(k) for k in ks])
    ax.set_xlabel("Vector weight (0 = BM25 only, 1 = vector only)")
    ax.set_ylabel("RRF constant k")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # White gaps between cells instead of borders.
    ax.set_xticks([x - 0.5 for x in range(1, len(weights))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(ks))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    midpoint = (max(value.values()) + min(value.values())) / 2
    for name, cell in (("best", tuning["best"]), ("plain RRF", tuning["default"])):
        x, y = weights.index(cell["vector_weight"]), ks.index(cell["rrf_k"])
        if name == "plain RRF" and cell == tuning["best"]:
            continue
        ax.text(
            x, y, f"{name}\n{cell['mrr_at_5']:.3f}", ha="center", va="center", fontsize=8,
            color="#ffffff" if cell["mrr_at_5"] > midpoint else INK,
        )
    bar = fig.colorbar(image, ax=ax, pad=0.02)
    bar.set_label("MRR@5 on dev questions", color=INK_SECONDARY)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    ax.set_title(
        f"Fusion tuning on the {tuning['questions']} dev questions",
        loc="left", fontsize=13, pad=12,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def summary_markdown(report: dict) -> str:
    n = report["meta"]["questions"]
    baseline = report["setups"]["vector"]
    lines = [
        "| Setup | Recall@5 | MRR@5 | Rank 1 | p50 ms | p95 ms | Added p95 vs vector | Zero-result queries |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, setup in report["setups"].items():
        latency = setup["latency_ms"]
        added = latency["p95"] - baseline["latency_ms"]["p95"]
        lines.append(
            f"| {setup['label']} | {setup['hits']}/{n} ({setup['recall_at_5']:.0%}) "
            f"| {setup['mrr_at_5']:.3f} | {setup['rank_1']}/{n} "
            f"| {latency['p50']:.1f} | {latency['p95']:.1f} "
            f"| {'baseline' if key == 'vector' else f'{added:+.1f}'} "
            f"| {setup['zero_result_queries']} |"
        )
    lines += ["", "Recall@5 by question type (hits / questions):", ""]
    categories = [c for c in CATEGORY_TITLES if c in baseline["by_category"]]
    lines.append("| Setup | " + " | ".join(CATEGORY_TITLES[c] for c in categories) + " |")
    lines.append("|---|" + "---|" * len(categories))
    for setup in report["setups"].values():
        cells = [f"{setup['by_category'][c]['hits']}/{setup['by_category'][c]['n']}" for c in categories]
        lines.append(f"| {setup['label']} | " + " | ".join(cells) + " |")
    lines += [
        "", "Question by question against vector only (rank of the right passage in the top 5;",
        "a miss counts as worse than any rank):", "",
        "| Setup | Better | Worse | Same |", "|---|---|---|---|",
    ]
    miss = report["meta"]["top_k"] + 1
    base_ranks = [q["rank"] or miss for q in baseline["per_question"]]
    for key, setup in report["setups"].items():
        if key == "vector":
            continue
        ranks = [q["rank"] or miss for q in setup["per_question"]]
        better = sum(r < b for r, b in zip(ranks, base_ranks))
        worse = sum(r > b for r, b in zip(ranks, base_ranks))
        lines.append(f"| {setup['label']} | {better} | {worse} | {n - better - worse} |")
    reranked = {k: s for k, s in report["setups"].items() if s["rerank"]}
    if reranked:
        lines += ["", "Reranking cost and what the reranker was given:", ""]
        lines.append("| Setup | Pairs scored per query | Rerank ms per query (mean) | Gold passage in the pool |")
        lines.append("|---|---|---|---|")
        for setup in reranked.values():
            pool = setup["candidate_recall"]
            lines.append(
                f"| {setup['label']} | {setup['rerank']['pairs_per_query']:.0f} "
                f"| {setup['rerank']['ms_per_query']:.0f} | {pool['hits']}/{n} in top {pool['depth']} |"
            )
    return "\n".join(lines) + "\n"


SCALE_SERIES = [  # key, label, color: fixed categorical order, never reassigned
    ("vector", "Vector only", "#2a78d6"),
    ("bm25", "BM25 only", "#eb6834"),
    ("hybrid", "Hybrid, plain RRF", "#1baf7a"),
    ("hybrid_rerank20", "Hybrid + rerank 20", "#eda100"),
]
SCALE_PANELS = [
    ("All 50 questions", ["code", "rare", "paraphrase", "mixed"]),
    ("Codes, rare terms and names", ["code", "rare"]),
    ("Paraphrased and mixed", ["paraphrase", "mixed"]),
]


def _share(setup: dict, categories: list[str]) -> tuple[int, int]:
    cells = [setup["by_category"][c] for c in categories]
    return sum(c["hits"] for c in cells), sum(c["n"] for c in cells)


def _level_names(report: dict) -> list[str]:
    """Tick label per corpus size; the fault-code test also says what was added."""
    names = [f"{level['passages']:,}" for level in report["levels"]]
    if report["meta"].get("condition") == "faults":
        added = ["base", "+ fault codes", "+ fault codes\n+ products"]
        names = [f"{name}\n{what}" for name, what in zip(names, added)]
    return names


def scale_chart(report: dict, out: Path, heading: str = "Same 50 questions, larger catalogue") -> None:
    """Recall@5 as the catalogue grows: one panel per group of question types."""
    levels = report["levels"]
    positions = list(range(len(levels)))
    fig, axes = plt.subplots(1, len(SCALE_PANELS), figsize=(13.5, 5.0), sharey=True)
    for ax, (title, categories) in zip(axes, SCALE_PANELS):
        ends = []
        for key, label, color in SCALE_SERIES:
            shares = [_share(level["setups"][key], categories) for level in levels]
            values = [hits / n for hits, n in shares]
            ax.plot(positions, values, color=color, linewidth=2, marker="o", markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
            ends.append([values[-1], f"{label}  {shares[-1][0]}/{shares[-1][1]}"])
        # Direct labels at the right end. Tied lines stack their labels upward from the
        # lowest marker, so no label ever sits beside another series' marker.
        ends.sort(key=lambda end: end[0])
        gap = 0.066
        heights = [end[0] for end in ends]
        for i in range(1, len(heights)):
            heights[i] = max(heights[i], heights[i - 1] + gap)
        for (value, text), height in zip(ends, heights):
            ax.annotate(text, (positions[-1], value), xytext=(positions[-1] + 0.14, height),
                        fontsize=9, color=INK, va="center",
                        arrowprops={"arrowstyle": "-", "color": AXIS, "linewidth": 0.8, "shrinkB": 5})
        ax.set_xlim(-0.2, positions[-1] + 1.15)
        ax.set_xticks(positions)
        ax.set_xticklabels(_level_names(report))
        ax.set_xlabel("Passages in the corpus")
        ax.set_ylim(0.0, 1.25)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
        ax.set_title(title, loc="left", fontsize=10.5, pad=8)
        _clean(ax)
    axes[0].set_ylabel("Recall@5")
    handles = [
        plt.Line2D([], [], color=color, linewidth=2, marker="o", markersize=7, label=label)
        for _, label, color in SCALE_SERIES
    ]
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.995, 0.985))
    fig.suptitle(heading, x=0.008, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def scale_markdown(report: dict) -> str:
    n = report["meta"]["questions"]
    labels = {key: setup["label"] for key, setup in report["levels"][0]["setups"].items()}
    sizes = [name.replace("\n", " ") for name in _level_names(report)]
    if report["meta"].get("condition") != "faults":
        sizes = [f"{size} passages" for size in sizes]
    lines = ["Recall@5 and MRR@5 on the 50 test questions as the catalogue grows:", ""]
    lines.append("| Setup | " + " | ".join(sizes) + " |")
    lines.append("|---|" + "---|" * len(sizes))
    for key, label in labels.items():
        cells = [f"{lv['setups'][key]['hits']}/{n} ({lv['setups'][key]['mrr_at_5']:.3f})" for lv in report["levels"]]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    for title, categories in SCALE_PANELS[1:]:
        lines += ["", f"{title} (hits / questions):", "", "| Setup | " + " | ".join(sizes) + " |",
                  "|---|" + "---|" * len(sizes)]
        for key, label in labels.items():
            cells = ["{}/{}".format(*_share(lv["setups"][key], categories)) for lv in report["levels"]]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    # Latency is in scale_test.json but not tabulated: one pass per question on a shared
    # machine was too noisy to compare across corpus sizes.
    return "\n".join(lines) + "\n"


EXACT_PANELS = [  # setup key, panel title
    ("hybrid", "Hybrid, plain RRF"),
    ("hybrid_tuned", "Hybrid, tuned RRF"),
    ("hybrid_rerank20", "Hybrid + rerank top 20"),
]
WITHOUT_EXACT = "#eb6834"  # categorical slot 2
WITH_EXACT = BLUE          # categorical slot 1


def exact_chart(report: dict, out: Path) -> None:
    """Recall@5 with and without exact-match routing, one panel per fusion setup.

    Vector search alone is drawn in gray in every panel as the baseline to beat.
    """
    levels = report["levels"]
    n = report["meta"]["questions"]
    positions = list(range(len(levels)))
    names = [f"{level['passages']:,}" for level in levels]
    fig, axes = plt.subplots(1, len(EXACT_PANELS), figsize=(13.5, 4.8), sharey=True)
    for ax, (key, title) in zip(axes, EXACT_PANELS):
        series = [
            ("vector", "Vector only", MUTED),
            (key, "Without exact match", WITHOUT_EXACT),
            (key + "_exact", "With exact match", WITH_EXACT),
        ]
        ends = []
        for setup_key, label, color in series:
            hits = [level["setups"][setup_key]["hits"] for level in levels]
            ax.plot(positions, [h / n for h in hits], color=color, linewidth=2, marker="o",
                    markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
                    zorder=4 if setup_key.endswith("_exact") else 3)
            ends.append([hits[-1] / n, f"{label}  {hits[-1]}/{n}",
                         INK_SECONDARY if setup_key == "vector" else INK])
        ends.sort(key=lambda end: end[0])
        gap = 0.028
        heights = [end[0] for end in ends]
        for i in range(1, len(heights)):
            heights[i] = max(heights[i], heights[i - 1] + gap)
        for (value, text, color), height in zip(ends, heights):
            ax.annotate(text, (positions[-1], value), xytext=(positions[-1] + 0.14, height),
                        fontsize=9, color=color, va="center",
                        arrowprops={"arrowstyle": "-", "color": AXIS, "linewidth": 0.8, "shrinkB": 5})
        ax.set_xlim(-0.2, positions[-1] + 1.45)
        ax.set_xticks(positions)
        ax.set_xticklabels(names)
        ax.set_xlabel("Passages in the corpus")
        ax.set_ylim(0.74, 0.98)
        ax.set_yticks([0.76, 0.80, 0.84, 0.88, 0.92, 0.96])
        ax.set_yticklabels([f"{round(v * n)}/{n}" for v in [0.76, 0.80, 0.84, 0.88, 0.92, 0.96]])
        ax.set_title(title, loc="left", fontsize=10.5, pad=8)
        _clean(ax)
    axes[0].set_ylabel("Recall@5 (right passage in the top 5)")
    handles = [
        plt.Line2D([], [], color=color, linewidth=2, marker="o", markersize=7, label=label)
        for label, color in (("Vector only", MUTED), ("Without exact match", WITHOUT_EXACT),
                             ("With exact match", WITH_EXACT))
    ]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.995, 0.985))
    fig.suptitle("Exact-match routing: same 50 questions, three corpus sizes",
                 x=0.008, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    results = Path(config.RESULTS_DIR)
    exact_path = results / "exact_match.json"
    if exact_path.exists():
        exact = json.loads(exact_path.read_text(encoding="utf-8"))
        if len(exact["levels"]) == 3 and all(len(lv["setups"]) == 7 for lv in exact["levels"]):
            exact_chart(exact, results / "exact_match_recall.png")
    scale_path = results / "scale_test.json"
    if scale_path.exists():
        scale = json.loads(scale_path.read_text(encoding="utf-8"))
        if len(scale["levels"]) > 1 and all(len(lv["setups"]) == len(scale["levels"][0]["setups"]) for lv in scale["levels"]):
            scale_chart(scale, results / "scale_recall.png")
            (results / "scale_summary.md").write_text(scale_markdown(scale), encoding="utf-8")
    faults_path = results / "scale_faults.json"
    if faults_path.exists():
        faults = json.loads(faults_path.read_text(encoding="utf-8"))
        if len(faults["levels"]) == 3 and all(len(lv["setups"]) == len(faults["levels"][0]["setups"]) for lv in faults["levels"]):
            scale_chart(faults, results / "scale_faults_recall.png",
                        heading="Same 50 questions, with 505 look-alike fault codes added")
            (results / "scale_faults_summary.md").write_text(scale_markdown(faults), encoding="utf-8")
    report = json.loads((results / "eval_test.json").read_text(encoding="utf-8"))
    accuracy_vs_latency(report, results / "accuracy_vs_latency.png")
    recall_by_category(report, results / "recall_by_category.png")
    (results / "summary.md").write_text(summary_markdown(report), encoding="utf-8")
    tuning_path = results / "tuning_dev.json"
    if tuning_path.exists():
        tuning_heatmap(json.loads(tuning_path.read_text(encoding="utf-8")), results / "fusion_tuning.png")
    print(f"wrote charts and summary.md to {results}")


if __name__ == "__main__":
    main()
