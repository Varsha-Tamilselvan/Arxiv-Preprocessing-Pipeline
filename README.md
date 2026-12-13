# arXiv LaTeX Preprocessing Pipeline

Turns raw arXiv LaTeX into clean plain text for NLP and LLM training.

## What it does

- Converts LaTeX to text with `pylatexenc`, keeping math and tables as LaTeX
- Extracts the abstract and body, and drops the bibliography and figures
- Redacts author details, email addresses and phone numbers
- Skips documents that time out, fail to parse or have almost no content
- Processes shards in parallel

## Installation

```bash
git clone https://github.com/Varsha-Tamilselvan/Arxiv-Preprocessing-Pipeline.git
cd Arxiv-Preprocessing-Pipeline
pip install -r requirements.txt
```

## Usage

Put shards named `*_arxiv.jsonl.gz` in the input folder (or in `Input/documents/`). Each record needs `id` and `text` fields.

```bash
python preprocessing.py --input Input --output Output --processes 8 --timeout 30
```

| Option | Default | Meaning |
|---|---|---|
| `--input` | `Input` | Input folder |
| `--output` | `Output` | Output folder |
| `--processes` | 80% of CPUs | Parallel workers |
| `--timeout` | 30 | Seconds allowed per document |
| `--max-recursion-depth` | 4000 | Limit for deeply nested LaTeX |
