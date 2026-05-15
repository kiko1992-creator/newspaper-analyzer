# visualizer.py
# Stage 10: Visualization of historical corpus analysis

import json
import csv
import logging
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — saves to file
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from collections import defaultdict

logger     = logging.getLogger("newspaper.visualizer")
EXPORT_DIR = Path("data") / "exports"
CLEAN_DIR  = Path("data") / "clean"
VIZ_DIR    = Path("data") / "exports" / "charts"


def load_csv(filename):
    """Load a CSV from data/exports/ and return list of row dicts."""
    path = EXPORT_DIR / filename
    if not path.exists():
        logger.error(f"File not found: {path}")
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def setup():
    """Create charts directory and set matplotlib style."""
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor" : "white",
        "axes.facecolor"   : "#f8f8f6",
        "axes.grid"        : True,
        "grid.alpha"       : 0.3,
        "font.family"      : "serif",
        "axes.titlesize"   : 13,
        "axes.labelsize"   : 11,
    })


def chart_keyword_timeline():
    """
    Line chart: keyword frequency per year.
    Shows how war-related vocabulary shifts 1916-1919.
    """
    rows = load_csv("keyword_timeline.csv")
    if not rows:
        return

    keywords = [k for k in rows[0].keys() if k != "year"]
    years    = [int(r["year"]) for r in rows]
    colors   = ["#c0392b", "#2980b9", "#27ae60",
                "#8e44ad", "#e67e22", "#2c3e50"]

    fig, ax = plt.subplots(figsize=(11, 6))

    for kw, color in zip(keywords, colors):
        counts = [int(r[kw]) for r in rows]
        ax.plot(years, counts, marker="o", linewidth=2,
                markersize=7, label=kw, color=color)
        # Annotate last point
        ax.annotate(
            kw, xy=(years[-1], counts[-1]),
            xytext=(5, 0), textcoords="offset points",
            fontsize=9, color=color
        )

    ax.set_title(
        "Keyword Frequency Across WWI Era Texts (1916-1919)",
        pad=15, fontweight="bold"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Word Count")
    ax.set_xticks(years)
    ax.legend(loc="upper left", fontsize=9)

    path = VIZ_DIR / "keyword_timeline.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


def chart_sentiment():
    """
    Horizontal bar chart: sentiment scores per text.
    Color-coded by compound score.
    """
    rows = load_csv("corpus_summary.csv")
    if not rows:
        return

    rows     = sorted(rows, key=lambda r: float(r["compound"]))
    titles   = [r["title"][:35] + "..." if len(r["title"]) > 35
                else r["title"] for r in rows]
    years    = [r["year"] for r in rows]
    compound = [float(r["compound"]) for r in rows]
    labels   = [f"{y} — {t}" for y, t in zip(years, titles)]

    colors = [
        "#27ae60" if c > 0.3 else
        "#f39c12" if c > 0.05 else
        "#c0392b"
        for c in compound
    ]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(labels, compound, color=colors, edgecolor="white",
                   linewidth=0.5, height=0.6)

    # Value labels on bars
    for bar, val in zip(bars, compound):
        ax.text(
            val + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}", va="center", fontsize=9
        )

    ax.axvline(x=0, color="#2c3e50", linewidth=1)
    ax.set_xlabel("VADER Compound Sentiment Score")
    ax.set_title(
        "Sentiment Analysis — WWI Era Corpus",
        pad=15, fontweight="bold"
    )

    # Legend
    pos_patch = mpatches.Patch(color="#27ae60", label="Positive (>0.3)")
    neu_patch = mpatches.Patch(color="#f39c12", label="Neutral (0.05-0.3)")
    neg_patch = mpatches.Patch(color="#c0392b", label="Negative (<0.05)")
    ax.legend(handles=[pos_patch, neu_patch, neg_patch],
              loc="lower right", fontsize=9)

    path = VIZ_DIR / "sentiment_scores.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


def chart_top_places():
    """
    Bar chart: most mentioned geographic locations across corpus.
    """
    rows = load_csv("entities.csv")
    if not rows:
        return

    # Count GPE entities across all texts
    place_counts = defaultdict(int)
    for row in rows:
        if row["entity_type"] == "GPE":
            name  = row["entity_name"].strip()
            count = int(row["count"])
            # Filter noise — only multi-character real place names
            if len(name) > 2 and not name.isupper():
                place_counts[name] += count

    # Top 15 places
    top_places = sorted(
        place_counts.items(), key=lambda x: x[1], reverse=True
    )[:15]

    if not top_places:
        logger.warning("No place entities found")
        return

    names  = [p[0] for p in top_places]
    counts = [p[1] for p in top_places]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(names, counts, color="#2980b9",
                  edgecolor="white", linewidth=0.5)

    # Value labels
    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            str(val), ha="center", fontsize=9
        )

    ax.set_title(
        "Most Mentioned Geographic Locations — WWI Era Corpus",
        pad=15, fontweight="bold"
    )
    ax.set_xlabel("Location")
    ax.set_ylabel("Total Mentions")
    plt.xticks(rotation=35, ha="right")

    path = VIZ_DIR / "top_places.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


def chart_word_counts():
    """
    Bar chart: word count per text, colored by category.
    Shows corpus composition.
    """
    rows = load_csv("corpus_summary.csv")
    if not rows:
        return

    rows   = sorted(rows, key=lambda r: int(r["word_count"]), reverse=True)
    titles = [
        r["title"][:30] + "..." if len(r["title"]) > 30
        else r["title"] for r in rows
    ]
    counts = [int(r["word_count"]) for r in rows]
    cats   = [r["category"] for r in rows]

    cat_colors = {
        "economics"    : "#e74c3c",
        "correspondence": "#3498db",
        "politics"     : "#2ecc71",
        "memoir"       : "#f39c12",
        "literature"   : "#9b59b6",
        "report"       : "#1abc9c",
    }
    colors = [cat_colors.get(c, "#95a5a6") for c in cats]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(titles, counts, color=colors,
                   edgecolor="white", linewidth=0.5, height=0.6)

    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_width() + 500,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}", va="center", fontsize=9
        )

    ax.set_xlabel("Word Count")
    ax.set_title(
        "Corpus Composition — Word Count by Text and Category",
        pad=15, fontweight="bold"
    )

    patches = [
        mpatches.Patch(color=v, label=k)
        for k, v in cat_colors.items()
        if k in cats
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9)

    path = VIZ_DIR / "corpus_composition.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


def run_visualization():
    """Generate all charts and save to data/exports/charts/."""
    setup()
    logger.info("=" * 55)
    logger.info("Generating visualizations...")
    logger.info("=" * 55)

    charts = []
    charts.append(chart_keyword_timeline())
    charts.append(chart_sentiment())
    charts.append(chart_top_places())
    charts.append(chart_word_counts())

    saved = [c for c in charts if c]
    logger.info(f"Generated {len(saved)} charts in {VIZ_DIR}/")
    return saved


if __name__ == "__main__":
    logging.basicConfig(
        level  = logging.INFO,
        format = "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt= "%Y-%m-%d %H:%M:%S",
    )
    charts = run_visualization()
    print(f"\nCharts saved to: {VIZ_DIR}/")
    for c in charts:
        if c:
            print(f"  {c}")