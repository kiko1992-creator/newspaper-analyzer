# main.py
# Stage 11: CLI entry point for the newspaper analyzer pipeline

import argparse
import logging
import sys
from pathlib import Path


def setup_logging(verbose=False):
    """Configure logging for CLI runs."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level  = level,
        format = "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt= "%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("newspaper")


def run_download(args, logger):
    """Run the download pipeline."""
    from src.downloader import run_download as _download
    logger.info("Starting download pipeline...")
    saved = _download()
    logger.info(f"Download complete: {saved} files saved")
    return saved


def run_clean(args, logger):
    """Run the cleaning pipeline."""
    from src.cleaner import run_cleaning
    logger.info("Starting cleaning pipeline...")
    results = run_cleaning()
    logger.info(f"Cleaning complete: {len(results)} files cleaned")
    return results


def run_analyze(args, logger):
    """Run the analysis pipeline."""
    from src.analyzer import (
        load_clean_files,
        corpus_frequency,
        frequency_by_year,
        print_frequency_table,
        analyze_sentiment,
        print_sentiment_table,
        topic_modeling,
        print_topics,
        run_ner,
        print_ner_results,
        export_results,
        export_ner_csv,
    )

    logger.info("Starting analysis pipeline...")
    records = load_clean_files()

    if not records:
        logger.error("No clean files found. Run --clean first.")
        raise SystemExit(1)

    # Word frequency
    if args.keyword:
        logger.info(f"Tracking keyword: '{args.keyword}'")
        by_year = frequency_by_year(records, args.keyword)
        print(f"\nKeyword '{args.keyword}' by year:")
        for year, count in by_year.items():
            if count > 0:
                bar = "#" * min(count, 40)
                print(f"  {year}: {count:>5}  {bar}")
    else:
        freq = corpus_frequency(records, top_n=20)
        print_frequency_table(freq, "Top 20 Corpus Words", top_n=20)

    # Sentiment
    if not args.no_sentiment:
        logger.info("Running sentiment analysis...")
        sentiment = analyze_sentiment(records)
        print_sentiment_table(sentiment)

    # Topic modeling
    topic_result = None
    if not args.no_topics:
        logger.info("Running topic modeling...")
        topic_result = topic_modeling(
            records,
            n_topics  = args.topics,
            n_top_words = 8,
        )
        if topic_result:
            topics, doc_topics, valid_recs = topic_result
            print_topics(topics)

    # NER
    ner_results = None
    if args.ner:
        logger.info("Running NER (slow)...")
        ner_results = run_ner(records, top_n=8)
        print_ner_results(ner_results, top_n=5)

    # Export
    if args.export:
        logger.info("Exporting results...")
        sentiment_for_export = analyze_sentiment(records) \
            if args.no_sentiment else sentiment
        export_results(records, sentiment_for_export, topic_result)
        if ner_results:
            export_ner_csv(ner_results)
        logger.info("Export complete")

    logger.info("Analysis complete")


def run_visualize(args, logger):
    """Run the visualization pipeline."""
    from src.visualizer import run_visualization
    logger.info("Generating visualizations...")
    charts = run_visualization()
    logger.info(f"Generated {len(charts)} charts")
    for c in charts:
        if c:
            print(f"  Saved: {c}")


def main():
    parser = argparse.ArgumentParser(
        description="Historical Newspaper Analyzer — WWI Era Corpus",
        epilog=(
            "Examples:\n"
            "  py src/main.py --download --clean --analyze --visualize\n"
            "  py src/main.py --analyze --keyword war\n"
            "  py src/main.py --analyze --topics 6 --export\n"
            "  py src/main.py --analyze --ner --export\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Pipeline stages ────────────────────────────────────────────────────
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download texts from Project Gutenberg",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean and preprocess raw downloaded texts",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run word frequency, sentiment, and topic analysis",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate matplotlib charts from exports",
    )

    # ── Analysis options ───────────────────────────────────────────────────
    parser.add_argument(
        "--keyword",
        type=str,
        default=None,
        help="Track a specific keyword across years (e.g. --keyword war)",
    )
    parser.add_argument(
        "--topics",
        type=int,
        default=5,
        help="Number of LDA topics to discover (default: 5)",
    )
    parser.add_argument(
        "--ner",
        action="store_true",
        help="Run named entity recognition (slow — adds ~15 min)",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export results to data/exports/ as CSV files",
    )
    parser.add_argument(
        "--no-sentiment",
        action="store_true",
        dest="no_sentiment",
        help="Skip sentiment analysis",
    )
    parser.add_argument(
        "--no-topics",
        action="store_true",
        dest="no_topics",
        help="Skip topic modeling",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show debug output",
    )

    args   = parser.parse_args()
    logger = setup_logging(args.verbose)

    # Require at least one stage
    if not any([args.download, args.clean, args.analyze, args.visualize]):
        parser.print_help()
        raise SystemExit(0)

    logger.info("=" * 55)
    logger.info("Historical Newspaper Analyzer")
    logger.info("=" * 55)

    if args.download:
        run_download(args, logger)

    if args.clean:
        run_clean(args, logger)

    if args.analyze:
        run_analyze(args, logger)

    if args.visualize:
        run_visualize(args, logger)

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()