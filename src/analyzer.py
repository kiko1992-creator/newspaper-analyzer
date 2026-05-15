# analyzer.py
# Stage 5: Word frequency analysis on historical corpus

import json
import logging
import re
from pathlib import Path
from collections import Counter

logger     = logging.getLogger("newspaper.analyzer")
CLEAN_DIR  = Path("data") / "clean"
EXPORT_DIR = Path("data") / "exports"

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall",
    "this", "that", "these", "those", "it", "its", "they", "them",
    "their", "we", "our", "you", "your", "he", "she", "his", "her",
    "i", "my", "me", "not", "no", "nor", "so", "yet", "both", "as",
    "if", "then", "than", "too", "very", "just", "more", "also",
    "which", "who", "whom", "what", "when", "where", "how", "all",
    "any", "each", "every", "much", "many", "such", "into", "through",
    "during", "before", "after", "above", "below", "between", "own",
    "same", "other", "there", "here", "about", "up", "out", "over",
    "under", "again", "further", "once", "only", "now", "s", "t",
    "can", "cannot", "upon", "without", "within", "among", "while",
    "one", "two", "three", "four", "five", "said", "say", "says",
    "shall", "must", "made", "make", "like", "know", "great", "per",
    "even", "still", "although", "however", "therefore", "thus",
}


def load_clean_files():
    """Load all cleaned JSON files. Returns list of record dicts."""
    files = sorted(CLEAN_DIR.glob("*.json"))
    if not files:
        logger.error(f"No files found in {CLEAN_DIR}")
        return []
    records = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            records.append(json.load(f))
    logger.info(f"Loaded {len(records)} texts from {CLEAN_DIR}")
    return records


def tokenize(text):
    """Extract lowercase alphabetic words from text."""
    return re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())


def word_frequency(text, remove_stopwords=True, top_n=50):
    """
    Count word frequencies in a text.
    Returns list of (word, count) tuples sorted by frequency.
    """
    words = tokenize(text)
    if remove_stopwords:
        words = [w for w in words if w not in STOPWORDS]
    counter = Counter(words)
    return counter.most_common(top_n)


def corpus_frequency(records, remove_stopwords=True, top_n=100):
    """
    Count word frequencies across the entire corpus.
    Returns list of (word, count) tuples.
    """
    all_words = []
    for rec in records:
        words = tokenize(rec["text"])
        if remove_stopwords:
            words = [w for w in words if w not in STOPWORDS]
        all_words.extend(words)
    counter = Counter(all_words)
    return counter.most_common(top_n)


def frequency_by_year(records, keyword):
    """
    Count how often a keyword appears per year.
    Returns dict: {year: count}
    """
    year_counts = {}
    for rec in records:
        year  = rec.get("year", 0)
        words = tokenize(rec["text"])
        count = words.count(keyword.lower())
        if year not in year_counts:
            year_counts[year] = 0
        year_counts[year] += count
    return dict(sorted(year_counts.items()))


def print_frequency_table(freq_list, title="Word Frequencies", top_n=20):
    """Print a formatted frequency table."""
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")
    print(f"  {'Rank':<5} {'Word':<20} {'Count':>8}  Bar")
    print(f"  {'-'*48}")
    max_count = freq_list[0][1] if freq_list else 1
    for rank, (word, count) in enumerate(freq_list[:top_n], 1):
        bar = "#" * int((count / max_count) * 20)
        print(f"  {rank:<5} {word:<20} {count:>8,}  {bar}")
    print(f"{'='*55}")


if __name__ == "__main__":
    logging.basicConfig(
        level  = logging.INFO,
        format = "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt= "%Y-%m-%d %H:%M:%S",
    )

    records = load_clean_files()
    if not records:
        raise SystemExit("No data found. Run cleaner.py first.")

    # ── Analysis 1: Corpus-wide top words ─────────────────────────────────
    corpus_freq = corpus_frequency(records, top_n=25)
    print_frequency_table(corpus_freq, "Top 25 Words — Entire Corpus", top_n=25)

    # ── Analysis 2: Top words per text ────────────────────────────────────
    print(f"\n{'='*55}")
    print("  Top 8 Words Per Text")
    print(f"{'='*55}")
    for rec in sorted(records, key=lambda r: r["year"]):
        freq     = word_frequency(rec["text"], top_n=8)
        top_words = ", ".join(f"{w}({c})" for w, c in freq)
        print(f"\n  {rec['year']} — {rec['title'][:45]}")
        print(f"    {top_words}")

    # ── Analysis 3: Keyword tracking across years ──────────────────────────
    print(f"\n{'='*55}")
    print("  Keyword Frequency By Year")
    print(f"{'='*55}")
    keywords = ["war", "germany", "peace", "army", "government", "enemy"]
    for kw in keywords:
        by_year = frequency_by_year(records, kw)
        total   = sum(by_year.values())
        years   = "  ".join(
            f"{y}:{c}" for y, c in by_year.items() if c > 0
        )
        print(f"\n  '{kw}' — total {total:,}")
        print(f"    {years}")

    # ── Analysis 4: Vocabulary comparison ────────────────────────────────
    print(f"\n{'='*55}")
    print("  Vocabulary Comparison: Earliest vs Latest Text")
    print(f"{'='*55}")
    sorted_recs = sorted(records, key=lambda r: r["year"])
    r1 = sorted_recs[0]
    r2 = sorted_recs[-1]
    words1 = set(w for w, _ in word_frequency(r1["text"], top_n=200))
    words2 = set(w for w, _ in word_frequency(r2["text"], top_n=200))
    only1  = sorted(words1 - words2)[:10]
    only2  = sorted(words2 - words1)[:10]
    shared = words1 & words2
    print(f"\n  Earliest: {r1['year']} — {r1['title'][:40]}")
    print(f"  Latest  : {r2['year']} — {r2['title'][:40]}")
    print(f"  Shared top words   : {len(shared)}")
    print(f"  Unique to earliest : {only1}")
    print(f"  Unique to latest   : {only2}")

    print("\nAnalysis complete.")
    