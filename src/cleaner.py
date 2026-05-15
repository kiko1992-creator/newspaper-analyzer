# cleaner.py
# Stage 4: Clean and preprocess historical text

import re
import json
import logging
from pathlib import Path

logger   = logging.getLogger("newspaper.cleaner")
RAW_DIR  = Path("data") / "raw"
CLEAN_DIR = Path("data") / "clean"


def clean_text(text):
    """
    Clean raw historical text for NLP analysis.

    Steps:
    1. Normalize whitespace and line breaks
    2. Remove page numbers and section markers
    3. Fix hyphenated line breaks (com-\nmon → common)
    4. Remove non-alphabetic noise
    5. Normalize to lowercase
    """

    # Step 1: Fix hyphenated line breaks
    # "sol-\ndier" → "soldier"
    text = re.sub(r"-\n(\w)", r"\1", text)

    # Step 2: Normalize line breaks and whitespace
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)     # max 2 consecutive newlines
    text = re.sub(r"[ \t]{2,}", " ", text)      # collapse multiple spaces

    # Step 3: Remove Roman numerals on their own line
    # e.g. "IV\n" or "XII\n"
    text = re.sub(r"^\s*[IVXLCDM]+\s*$", "", text, flags=re.MULTILINE)

    # Step 4: Remove page numbers (standalone numbers)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)

    # Step 5: Remove project gutenberg internal markers
    text = re.sub(r"\[Illustration[^\]]*\]", "", text)
    text = re.sub(r"\[Footnote[^\]]*\]", "", text)
    text = re.sub(r"\*{3,}", "", text)

    # Step 6: Normalize quotes and dashes
    text = re.sub(r"[''']", "'", text)
    text = re.sub(r"[\u2018\u2019\u201a]", "'", text)
    text = re.sub(r"[\u201c\u201d\u201e]", '"', text)

    # Step 7: Remove URLs and email addresses
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)

    # Step 8: Final whitespace cleanup
    text = text.strip()

    return text


def tokenize_sentences(text):
    """
    Split text into sentences using simple rules.
    Returns list of sentence strings.
    """
    # Split on sentence-ending punctuation followed by space and capital
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    # Filter out very short fragments
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences


def tokenize_words(text):
    """
    Split text into words.
    Returns list of lowercase alphabetic tokens.
    """
    words = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
    return words


def get_word_count(text):
    """Count words in text."""
    return len(tokenize_words(text))


def process_file(raw_path):
    """
    Load one raw JSON file, clean its text, and save to data/clean/.

    Returns the cleaned record dict.
    """
    with open(raw_path, encoding="utf-8") as f:
        record = json.load(f)

    raw_text = record.get("text", "") or record.get("ocr_text", "")

    if not raw_text:
        logger.warning(f"No text found in {raw_path.name}")
        return None

    logger.info(f"Cleaning: {raw_path.name}")
    logger.info(f"  Raw length  : {len(raw_text):,} characters")

    cleaned = clean_text(raw_text)
    words   = tokenize_words(cleaned)

    logger.info(f"  Clean length: {len(cleaned):,} characters")
    logger.info(f"  Word count  : {len(words):,} words")

    # Build clean record
    clean_record = {
        "source"      : record.get("source", "unknown"),
        "title"       : record.get("title", ""),
        "year"        : record.get("year", 0),
        "category"    : record.get("category", ""),
        "url"         : record.get("url", ""),
        "raw_chars"   : len(raw_text),
        "clean_chars" : len(cleaned),
        "word_count"  : len(words),
        "text"        : cleaned,
    }

    # Save to data/clean/
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = CLEAN_DIR / raw_path.name
    with open(clean_path, "w", encoding="utf-8") as f:
        json.dump(clean_record, f, indent=2, ensure_ascii=False)

    return clean_record


def run_cleaning():
    """
    Process all raw JSON files and save cleaned versions.
    Returns list of clean record dicts.
    """
    logger.info("=" * 55)
    logger.info("Text Cleaning Pipeline")
    logger.info("=" * 55)

    raw_files = sorted(RAW_DIR.glob("*.json"))
    if not raw_files:
        logger.warning(f"No files found in {RAW_DIR}")
        return []

    logger.info(f"Found {len(raw_files)} files to clean")

    results = []
    for raw_path in raw_files:
        record = process_file(raw_path)
        if record:
            results.append(record)

    logger.info("=" * 55)
    logger.info(f"Cleaned {len(results)}/{len(raw_files)} files")

    total_words = sum(r["word_count"] for r in results)
    logger.info(f"Total corpus size: {total_words:,} words")
    logger.info(f"Saved to: {CLEAN_DIR}/")
    logger.info("=" * 55)

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level  = logging.INFO,
        format = "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt= "%Y-%m-%d %H:%M:%S",
    )
    results = run_cleaning()

    # Print summary table
    print(f"\n{'Title':<45} {'Year':<6} {'Words':>10}")
    print("-" * 65)
    for r in sorted(results, key=lambda x: x["year"]):
        print(f"{r['title'][:44]:<45} {r['year']:<6} {r['word_count']:>10,}")
    print("-" * 65)
    total = sum(r["word_count"] for r in results)
    print(f"{'TOTAL':<45} {'':6} {total:>10,}")