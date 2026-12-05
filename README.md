# Unofficial FSB AI Sound Practices Assistant

A chatbot that answers questions about the FSB report *Sound Practices for Responsible Adoption of Artificial Intelligence* (15 October 2026), cites the page, and reports measured quality.

Unofficial and non-commercial. Not affiliated with or endorsed by the Financial Stability Board. The report is fetched from fsb.org at build time and is not stored in this repo.

## Problem
_TODO (yours)_

## Architecture
_TODO (yours): ingestion -> chunking -> FastEmbed + Qdrant (in memory) -> retrieval -> answer model (OpenRouter free) -> cited answer._

## Results

Fill from `eval/run.py`. Record the model behind every row.

| # | Setup | hit@5 | MRR | Answers correct | Refusals | Input tokens/q | Latency/q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Vector search only | | | | | | |
| 2 | + BM25 hybrid | | | | | | |
| 3 | + reranker | | | | | | |
| 4 | Full report, no retrieval | | | | | | |

## Chunking and prompt choices
_TODO (yours)_

## Trade-offs and limits
_TODO (yours). Free OpenRouter models: 50 requests a day; NVIDIA's free endpoint logs usage._

## Run locally
```bash
uv venv && uv pip install -e ".[dev]"
python scripts/fetch_pdf.py
cp .env.example .env   # add OPENROUTER_API_KEY
uvicorn app.main:app --reload
pytest
python eval/run.py --retrieval --mode dense
```
