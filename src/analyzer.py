# analyzer.py
# Stage 6: Word frequency + Sentiment analysis

import json
import logging
import re
from pathlib import Path
from collections import Counter
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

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
    """Load all cleaned JSON files."""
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
    """Extract lowercase alphabetic words."""
    return re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())


def word_frequency(text, remove_stopwords=True, top_n=50):
    """Count word frequencies. Returns list of (word, count) tuples."""
    words = tokenize(text)
    if remove_stopwords:
        words = [w for w in words if w not in STOPWORDS]
    return Counter(words).most_common(top_n)


def corpus_frequency(records, remove_stopwords=True, top_n=100):
    """Count word frequencies across entire corpus."""
    all_words = []
    for rec in records:
        words = tokenize(rec["text"])
        if remove_stopwords:
            words = [w for w in words if w not in STOPWORDS]
        all_words.extend(words)
    return Counter(all_words).most_common(top_n)


def frequency_by_year(records, keyword):
    """Count keyword appearances per year. Returns {year: count}."""
    year_counts = {}
    for rec in records:
        year  = rec.get("year", 0)
        words = tokenize(rec["text"])
        count = words.count(keyword.lower())
        year_counts[year] = year_counts.get(year, 0) + count
    return dict(sorted(year_counts.items()))


def print_frequency_table(freq_list, title="Word Frequencies", top_n=20):
    """Print formatted frequency table."""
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


def analyze_sentiment(records):
    """
    Run VADER sentiment analysis on each text.
    Splits into 500-word chunks for stable scoring.
    Returns list of sentiment result dicts.
    """
    sia     = SentimentIntensityAnalyzer()
    results = []

    for rec in records:
        text  = rec["text"]
        title = rec["title"]
        year  = rec["year"]

        words  = text.split()
        chunks = [
            " ".join(words[i:i+500])
            for i in range(0, len(words), 500)
        ]

        if not chunks:
            continue

        chunk_scores = [sia.polarity_scores(chunk) for chunk in chunks]

        avg_compound = sum(s["compound"] for s in chunk_scores) / len(chunk_scores)
        avg_pos      = sum(s["pos"]      for s in chunk_scores) / len(chunk_scores)
        avg_neg      = sum(s["neg"]      for s in chunk_scores) / len(chunk_scores)
        avg_neu      = sum(s["neu"]      for s in chunk_scores) / len(chunk_scores)

        result = {
            "title"   : title,
            "year"    : year,
            "compound": round(avg_compound, 4),
            "positive": round(avg_pos, 4),
            "negative": round(avg_neg, 4),
            "neutral" : round(avg_neu, 4),
            "chunks"  : len(chunks),
        }
        results.append(result)
        logger.info(
            f"  {year} — {title[:40]:<40} compound={avg_compound:+.3f}"
        )

    return sorted(results, key=lambda r: r["year"])


def print_sentiment_table(results):
    """Print formatted sentiment table."""
    print(f"\n{'='*70}")
    print("  Sentiment Analysis — WWI Era Corpus")
    print(f"{'='*70}")
    print(f"  {'Year':<6} {'Compound':>9} {'Pos':>7} {'Neg':>7}  Title")
    print(f"  {'-'*65}")

    for r in results:
        print(
            f"  {r['year']:<6} {r['compound']:>+9.4f} "
            f"{r['positive']:>7.4f} {r['negative']:>7.4f}  "
            f"{r['title'][:38]}"
        )

    print(f"{'='*70}")

    if results:
        most_pos = max(results, key=lambda r: r["compound"])
        most_neg = min(results, key=lambda r: r["compound"])
        print(f"\n  Most positive: {most_pos['year']} — {most_pos['title']}")
        print(f"  Most negative: {most_neg['year']} — {most_neg['title']}")


if __name__ == "__main__":
    logging.basicConfig(
        level  = logging.INFO,
        format = "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt= "%Y-%m-%d %H:%M:%S",
    )

    records = load_clean_files()
    if not records:
        raise SystemExit("No data. Run cleaner.py first.")

    # ── Analysis 1: Corpus-wide top words ─────────────────────────────────
    corpus_freq = corpus_frequency(records, top_n=25)
    print_frequency_table(
        corpus_freq, "Top 25 Words — Entire Corpus", top_n=25
    )

    # ── Analysis 2: Top words per text ────────────────────────────────────
    print(f"\n{'='*55}")
    print("  Top 8 Words Per Text")
    print(f"{'='*55}")
    for rec in sorted(records, key=lambda r: r["year"]):
        freq      = word_frequency(rec["text"], top_n=8)
        top_words = ", ".join(f"{w}({c})" for w, c in freq)
        print(f"\n  {rec['year']} — {rec['title'][:45]}")
        print(f"    {top_words}")

    # ── Analysis 3: Keyword tracking across years ──────────────────────────
    print(f"\n{'='*55}")
    print("  Keyword Frequency By Year")
    print(f"{'='*55}")
    for kw in ["war", "germany", "peace", "army", "government", "enemy"]:
        by_year = frequency_by_year(records, kw)
        total   = sum(by_year.values())
        years   = "  ".join(
            f"{y}:{c}" for y, c in by_year.items() if c > 0
        )
        print(f"\n  '{kw}' — total {total:,}")
        print(f"    {years}")

    # ── Analysis 4: Vocabulary comparison ─────────────────────────────────
    print(f"\n{'='*55}")
    print("  Vocabulary Comparison: Earliest vs Latest")
    print(f"{'='*55}")
    sorted_recs = sorted(records, key=lambda r: r["year"])
    r1     = sorted_recs[0]
    r2     = sorted_recs[-1]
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

    # ── Analysis 5: Sentiment analysis ────────────────────────────────────
    print(f"\n{'='*55}")
    print("  Running Sentiment Analysis...")
    print(f"{'='*55}")
    sentiment_results = analyze_sentiment(records)
    print_sentiment_table(sentiment_results)

    print("\nAnalysis complete.")