# PixelSeek: Caption-Based Image Search and Ranking

Search 40,504 real MS COCO images by describing them in words. Text goes through TF-IDF + SVD (LSA) into 512 numbers, FAISS finds the 50 nearest images, and a reranker reorders them by word overlap and category. Served with FastAPI; new images can be added to the live index through a Kafka consumer.

## Results

Measured with `experiments/known_item_eval.py`, saved in `results/known_item_eval.json`.

Each COCO image has about five captions written by different people. One caption is held out as the search query and the image is indexed on the others only. The search has to find that exact image among all 40,504. 2,000 queries:

| | Recall@1 | Recall@10 (95% CI) | MRR@10 | Latency p50 / p99 (CPU) |
|---|---|---|---|---|
| Vector search | 9.3% | 29.8% (27.8 to 31.7) | 0.149 | 58 / 127 ms |
| With reranker | **11.0%** | **31.7%** (29.7 to 33.7) | **0.165** | 59 / 128 ms |

The reranker helps a little. Many COCO images show near-identical scenes, so another good match counts as a miss here.

**Correction.** Earlier versions of this README reported NDCG@10 of 0.81 vs 0.64 and MRR of 0.74. No run in this repo supports those numbers and they have been removed. `experiments/run_experiment.py` scores about 0.99, but its relevance labels are word overlap with the query, which the reranker also uses, so it is only a check that the code runs.

## How it works

```
query text -> TF-IDF + SVD (512 dims) -> FAISS IVF index -> top 50 -> reranker -> FastAPI
                                             ^
                       Kafka consumer adds new assets while serving
```

| Folder | Contents |
|---|---|
| `src/` | embedder, FAISS index, reranker, corpus builder, metrics |
| `api/` | FastAPI app: `/search`, `/health`, `/stats` |
| `stream/` | Kafka producer and consumer for live index updates |
| `scripts/` | download the captions, build the index |
| `experiments/` | the held-out test above and the MLflow comparison |
| `tests/` | 46 tests |

## Run it

```bash
pip install -r requirements.txt
python scripts/ingest_corpus.py            # downloads COCO val2014 captions
python scripts/build_index.py
python experiments/known_item_eval.py      # reproduces the table
uvicorn api.main:app --port 8000
pytest tests/
```

## Limitations

- **Search uses caption text, not pixels.** `src/embedder.py` includes a CLIP embedder for image search, but it has not been run or evaluated here.
- The Kafka code is tested without a broker.
- Category weights in the reranker are hand-set, not learned.
