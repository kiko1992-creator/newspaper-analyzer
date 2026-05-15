# analyzer.py
# Stage 6: Word frequency + Sentiment analysis

import csv
import json
import logging
import re
from pathlib import Path
from collections import Counter
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import nltk
from nltk import ne_chunk, pos_tag, word_tokenize
from nltk.tree import Tree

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

def topic_modeling(records, n_topics=5, n_top_words=10):
    """
    Run LDA topic modeling on the corpus.

    Parameters:
        records    : list of clean text records
        n_topics   : number of topics to discover
        n_top_words: words per topic to display

    Returns:
        list of topic dicts with top words and weights
    """
    # Filter records with enough text
    valid = [r for r in records if r["word_count"] > 100]
    if len(valid) < 2:
        logger.warning("Not enough texts for topic modeling")
        return []

    logger.info(f"Running LDA on {len(valid)} texts — {n_topics} topics")

    # Build document-term matrix
    # max_features limits vocabulary size for speed
    # min_df=1 means word must appear in at least 1 document
    vectorizer = CountVectorizer(
        max_features = 2000,
        min_df       = 1,
        max_df       = 0.95,
        stop_words   = list(STOPWORDS),
        token_pattern= r"\b[a-zA-Z]{3,}\b",
    )

    texts = [r["text"] for r in valid]
    dtm   = vectorizer.fit_transform(texts)

    logger.info(f"Document-term matrix: {dtm.shape}")

    # Run LDA
    lda = LatentDirichletAllocation(
        n_components     = n_topics,
        random_state     = 42,
        max_iter         = 20,
        learning_method  = "batch",
    )
    lda.fit(dtm)

    # Extract top words per topic
    vocab  = vectorizer.get_feature_names_out()
    topics = []

    for topic_idx, topic_weights in enumerate(lda.components_):
        top_indices = topic_weights.argsort()[-n_top_words:][::-1]
        top_words   = [vocab[i] for i in top_indices]
        top_weights = [round(topic_weights[i], 2) for i in top_indices]

        topics.append({
            "topic_id"  : topic_idx + 1,
            "top_words" : top_words,
            "top_weights": top_weights,
        })

    # Get dominant topic per document
    doc_topics = lda.transform(dtm)
    for i, rec in enumerate(valid):
        dominant = doc_topics[i].argmax() + 1
        logger.info(
            f"  {rec['year']} {rec['title'][:40]:<40} "
            f"→ Topic {dominant}"
        )

    return topics, doc_topics, valid


def print_topics(topics):
    """Print topic modeling results."""
    print(f"\n{'='*60}")
    print("  LDA Topic Modeling — Discovered Themes")
    print(f"{'='*60}")

    for t in topics:
        words = ", ".join(t["top_words"])
        print(f"\n  Topic {t['topic_id']}:")
        print(f"    {words}")

    print(f"{'='*60}")

def export_results(records, sentiment_results, topic_result):
    """
    Export all analysis results to data/exports/ as CSV files.
    Creates three files:
      - corpus_summary.csv    : one row per text with metadata + sentiment
      - keyword_timeline.csv  : keyword frequency per year
      - topic_assignments.csv : dominant topic per text
    """
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    import csv

    

    # ── File 1: Corpus summary ─────────────────────────────────────────────
    summary_path = EXPORT_DIR / "corpus_summary.csv"
    sentiment_by_title = {r["title"]: r for r in sentiment_results}

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "year", "title", "category", "word_count",
            "compound", "positive", "negative", "neutral"
        ])
        writer.writeheader()
        for rec in sorted(records, key=lambda r: r["year"]):
            sent = sentiment_by_title.get(rec["title"], {})
            writer.writerow({
                "year"      : rec["year"],
                "title"     : rec["title"],
                "category"  : rec.get("category", ""),
                "word_count": rec["word_count"],
                "compound"  : sent.get("compound", ""),
                "positive"  : sent.get("positive", ""),
                "negative"  : sent.get("negative", ""),
                "neutral"   : sent.get("neutral", ""),
            })
    logger.info(f"Saved: {summary_path}")

    # ── File 2: Keyword timeline ───────────────────────────────────────────
    keywords     = ["war", "germany", "peace", "army", "government", "enemy"]
    timeline_path = EXPORT_DIR / "keyword_timeline.csv"

    with open(timeline_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["year"] + keywords)
        writer.writeheader()
        all_years = sorted(set(r["year"] for r in records))
        kw_by_year = {
            kw: frequency_by_year(records, kw) for kw in keywords
        }
        for year in all_years:
            row = {"year": year}
            for kw in keywords:
                row[kw] = kw_by_year[kw].get(year, 0)
            writer.writerow(row)
    logger.info(f"Saved: {timeline_path}")

    # ── File 3: Topic assignments ──────────────────────────────────────────
    if topic_result:
        topics, doc_topics, valid_recs = topic_result
        topic_path = EXPORT_DIR / "topic_assignments.csv"

        with open(topic_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "year", "title", "dominant_topic",
                "confidence", "topic_words"
            ])
            writer.writeheader()
            for i, rec in enumerate(valid_recs):
                dominant   = int(doc_topics[i].argmax()) + 1
                confidence = round(float(doc_topics[i].max()), 4)
                top_words  = ", ".join(topics[dominant-1]["top_words"][:5])
                writer.writerow({
                    "year"          : rec["year"],
                    "title"         : rec["title"],
                    "dominant_topic": dominant,
                    "confidence"    : confidence,
                    "topic_words"   : top_words,
                })
        logger.info(f"Saved: {topic_path}")

    logger.info(f"All exports saved to {EXPORT_DIR}/")

def extract_entities(text, max_chars=50000):
    """
    Extract named entities from text using NLTK.

    Uses a sample of the text (max_chars) for speed.
    Returns dict with entity types as keys and
    Counter of entity strings as values.

    Entity types: PERSON, GPE (countries/cities), ORGANIZATION
    """
    # Sample text for speed — full 280k word Keynes text is slow
    sample = text[:max_chars]

    # Tokenize into sentences then words
    sentences = nltk.sent_tokenize(sample)

    entities = {
        "PERSON"      : Counter(),
        "GPE"         : Counter(),   # Geo-political entity
        "ORGANIZATION": Counter(),
    }

    for sent in sentences:
        try:
            tokens  = word_tokenize(sent)
            tagged  = pos_tag(tokens)
            chunked = ne_chunk(tagged, binary=False)

            for subtree in chunked:
                if isinstance(subtree, Tree):
                    entity_type = subtree.label()
                    entity_name = " ".join(
                        word for word, tag in subtree.leaves()
                    )
                    if entity_type in entities:
                        entities[entity_type][entity_name] += 1
        except Exception:
            continue

    return entities


def run_ner(records, top_n=10):
    """
    Run NER on all texts and print top entities per type.
    Returns list of result dicts.
    """
    results = []

    for rec in sorted(records, key=lambda r: r["year"]):
        title = rec["title"]
        year  = rec["year"]

        logger.info(f"NER: {year} — {title[:45]}")
        entities = extract_entities(rec["text"])

        result = {
            "year"        : year,
            "title"       : title,
            "persons"     : entities["PERSON"].most_common(top_n),
            "places"      : entities["GPE"].most_common(top_n),
            "organizations": entities["ORGANIZATION"].most_common(top_n),
        }
        results.append(result)

    return results


def print_ner_results(ner_results, top_n=5):
    """Print NER results in a readable format."""
    print(f"\n{'='*60}")
    print("  Named Entity Recognition — WWI Era Corpus")
    print(f"{'='*60}")

    for r in ner_results:
        print(f"\n  {r['year']} — {r['title'][:50]}")
        print(f"  {'-'*55}")

        if r["persons"]:
            persons = ", ".join(
                f"{n}({c})" for n, c in r["persons"][:top_n]
            )
            print(f"  People  : {persons}")

        if r["places"]:
            places = ", ".join(
                f"{n}({c})" for n, c in r["places"][:top_n]
            )
            print(f"  Places  : {places}")

        if r["organizations"]:
            orgs = ", ".join(
                f"{n}({c})" for n, c in r["organizations"][:top_n]
            )
            print(f"  Orgs    : {orgs}")

    print(f"{'='*60}")


def export_ner_csv(ner_results):
    """Export NER results to data/exports/entities.csv."""
    import csv
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / "entities.csv"

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "year", "title", "entity_type", "entity_name", "count"
        ])
        writer.writeheader()
        for r in ner_results:
            for name, count in r["persons"]:
                writer.writerow({
                    "year": r["year"], "title": r["title"],
                    "entity_type": "PERSON",
                    "entity_name": name, "count": count
                })
            for name, count in r["places"]:
                writer.writerow({
                    "year": r["year"], "title": r["title"],
                    "entity_type": "GPE",
                    "entity_name": name, "count": count
                })
            for name, count in r["organizations"]:
                writer.writerow({
                    "year": r["year"], "title": r["title"],
                    "entity_type": "ORGANIZATION",
                    "entity_name": name, "count": count
                })

    logger.info(f"NER export saved: {path}")
    return path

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

    # ── Analysis 6: Topic modeling ────────────────────────────────────────
    print(f"\n{'='*55}")
    print("  Running Topic Modeling (LDA)...")
    print(f"{'='*55}")
    topic_result = topic_modeling(records, n_topics=5, n_top_words=10)
    if topic_result:
        topics, doc_topics, valid_recs = topic_result
        print_topics(topics)

        print(f"\n{'='*55}")
        print("  Dominant Topic Per Text")
        print(f"{'='*55}")
        for i, rec in enumerate(valid_recs):
            dominant    = doc_topics[i].argmax() + 1
            confidence  = round(doc_topics[i].max(), 3)
            print(
                f"  {rec['year']} — {rec['title'][:40]:<42} "
                f"Topic {dominant} ({confidence:.3f})"
            )
  
  # ── Analysis 7: Named Entity Recognition ──────────────────────────────
    print(f"\n{'='*55}")
    print("  Running Named Entity Recognition...")
    print("  (This takes 1-2 minutes — processing text chunks)")
    print(f"{'='*55}")
    ner_results = run_ner(records, top_n=10)
    print_ner_results(ner_results, top_n=5)
    export_ner_csv(ner_results)
    
  # ── Export results ─────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("  Exporting Results...")
    print(f"{'='*55}")
    export_results(records, sentiment_results, topic_result)

    print("\nAnalysis complete.")