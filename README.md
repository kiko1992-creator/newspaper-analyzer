# Historical Newspaper Analyzer

A computational history pipeline for analyzing WWI-era texts (1916-1919).

## Corpus
7 historical texts from Project Gutenberg — 561,000 words:
- The War on All Fronts England (1916)
- My Four Years in Germany (1917)
- Woodrow Wilson War Messages (1917)
- World War One British Poets (1918)
- The Economic Consequences of Peace, Keynes (1919)
- The War With Germany Statistical Report (1919)

## Analyses
- Word frequency and keyword tracking across years
- VADER sentiment analysis per text
- LDA topic modeling (5 topics)
- Named entity recognition (people, places, organizations)
- Structured CSV exports
- Matplotlib visualizations

## Pipeline
```bash
# Full pipeline
py src/main.py --download --clean --analyze --export --visualize

# Track a keyword
py src/main.py --analyze --keyword peace

# Analysis only, no NER
py src/main.py --analyze --export --no-sentiment
```

## Setup
```bash
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Key findings
- 'germany' appears 523 times — overwhelmingly in 1919 postwar texts
- British war poetry scores highest sentiment (+0.80)
- Keynes' economic analysis scores lowest sentiment (+0.08)
- LDA reveals French-language content embedded in English war correspondence
- Clemenceau, Wilson, Lloyd George identified as top people in 1919 texts

## Author
Kiril Mickovski