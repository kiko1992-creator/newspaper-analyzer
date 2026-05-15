# downloader.py
# Stage 3: Download historical texts from Project Gutenberg

import urllib.request
import urllib.parse
import json
import time
import logging
from pathlib import Path

logger  = logging.getLogger("newspaper.downloader")
RAW_DIR = Path("data") / "raw"

# ── Gutenberg text IDs — WWI era documents ─────────────────────────────────
# Format: (gutenberg_id, title, year, category)
GUTENBERG_TEXTS = [
    (4766,  "My Four Years in Germany",           1917, "memoir"),
    (7327,  "Over the Top",                        1917, "memoir"),
    (17553, "The War on All Fronts England",       1916, "correspondence"),
    (21665, "Woodrow Wilson War Messages",         1917, "politics"),
    (9855,  "World War One British Poets",         1918, "literature"),
    (3268,  "The Economic Consequences of Peace", 1919, "economics"),
    (15776, "The War With Germany Statistical",   1919, "report"),
]

GUTENBERG_BASE = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
MIRROR_BASE    = "https://gutenberg.pglaf.org/{id}/pg{id}.txt"


def fetch_text(url):
    """Download plain text from a URL using urllib."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "newspaper-analyzer-research/1.0 (academic)"
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            # Try UTF-8 first, fall back to latin-1
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                return raw.decode("latin-1")
    except Exception as e:
        logger.warning(f"Fetch failed for {url}: {e}")
        return None


def download_gutenberg_text(gutenberg_id, title, year, category):
    """
    Download one text from Project Gutenberg.
    Tries primary URL then mirror.
    Returns dict with metadata and text, or None on failure.
    """
    primary_url = GUTENBERG_BASE.format(id=gutenberg_id)
    mirror_url  = MIRROR_BASE.format(id=gutenberg_id)

    logger.info(f"Downloading: {title} ({year}) — ID {gutenberg_id}")

    text = fetch_text(primary_url)
    if not text:
        logger.info(f"  Primary failed, trying mirror...")
        time.sleep(2)
        text = fetch_text(mirror_url)

    if not text:
        logger.warning(f"  Failed to download: {title}")
        return None

    logger.info(f"  Downloaded: {len(text):,} characters")
    return text


def clean_gutenberg_header(text):
    """
    Remove Project Gutenberg header and footer boilerplate.
    Real text starts after *** START OF ... *** marker.
    """
    # Find start marker
    start_markers = [
        "*** START OF THIS PROJECT GUTENBERG",
        "***START OF THIS PROJECT GUTENBERG",
        "*** START OF THE PROJECT GUTENBERG",
        "*END*THE SMALL PRINT",
    ]
    start_pos = 0
    for marker in start_markers:
        pos = text.find(marker)
        if pos != -1:
            # Skip to end of that line
            start_pos = text.find("\n", pos) + 1
            break

    # Find end marker
    end_markers = [
        "*** END OF THIS PROJECT GUTENBERG",
        "***END OF THIS PROJECT GUTENBERG",
        "*** END OF THE PROJECT GUTENBERG",
        "End of Project Gutenberg",
    ]
    end_pos = len(text)
    for marker in end_markers:
        pos = text.find(marker)
        if pos != -1:
            end_pos = pos
            break

    cleaned = text[start_pos:end_pos].strip()
    return cleaned


def save_raw_text(text, gutenberg_id, title, year, category):
    """Save downloaded text and metadata to data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    safe_title = "".join(
        c for c in title[:40] if c.isalnum() or c in " _-"
    ).strip().replace(" ", "_")

    filename = f"{year}_{safe_title}_pg{gutenberg_id}.json"

    record = {
        "source"      : "project_gutenberg",
        "gutenberg_id": gutenberg_id,
        "title"       : title,
        "year"        : year,
        "category"    : category,
        "url"         : GUTENBERG_BASE.format(id=gutenberg_id),
        "char_count"  : len(text),
        "word_count"  : len(text.split()),
        "text"        : text,
    }

    path = RAW_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    logger.info(f"  Saved: {filename} ({record['word_count']:,} words)")
    return path


def run_download():
    """
    Download all Gutenberg texts in the corpus list.
    Returns count of successfully downloaded texts.
    """
    logger.info("=" * 55)
    logger.info("Project Gutenberg — WWI Era Historical Corpus")
    logger.info("=" * 55)

    saved = 0
    failed = []

    for gutenberg_id, title, year, category in GUTENBERG_TEXTS:
        raw_text = download_gutenberg_text(
            gutenberg_id, title, year, category
        )

        if raw_text:
            # Strip Gutenberg boilerplate
            clean_text = clean_gutenberg_header(raw_text)

            if len(clean_text) < 1000:
                logger.warning(f"  Text too short after cleaning: {len(clean_text)} chars")
                clean_text = raw_text   # use raw if cleaning went wrong

            save_raw_text(clean_text, gutenberg_id, title, year, category)
            saved += 1
        else:
            failed.append(title)

        # Gutenberg asks for politeness between requests
        time.sleep(3)

    logger.info("=" * 55)
    logger.info(f"Complete: {saved}/{len(GUTENBERG_TEXTS)} texts downloaded")
    if failed:
        logger.warning(f"Failed: {failed}")
    logger.info(f"Files saved to: {RAW_DIR}/")
    logger.info("=" * 55)

    return saved


if __name__ == "__main__":
    logging.basicConfig(
        level  = logging.INFO,
        format = "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt= "%Y-%m-%d %H:%M:%S",
    )
    run_download()