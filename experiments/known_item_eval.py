"""
known_item_eval.py
------------------
A fair retrieval test on MS COCO captions.

Each image has about five captions written by different people. One caption is held out
as the search query; the image is indexed on the others only. The one correct answer is
the image the caption was written for. The vocabulary and SVD never see the held-out
captions.

    python scripts/ingest_corpus.py
    python experiments/known_item_eval.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.corpus import _extract_tags, load_asset_lookup
from src.embedder import LSAEmbedder
from src.indexer import FAISSIndexer
from src.reranker import Reranker

RECALL_K, N_QUERIES, SEED = 50, 2000, 42


def summarise(ranks, latencies):
    r = np.array(ranks, dtype=float)
    boot = np.random.default_rng(SEED).choice(r, (2000, len(r)))
    hit10 = (boot <= 10).mean(axis=1)
    return {"recall@1": round(float((r <= 1).mean()), 4), "recall@10": round(float((r <= 10).mean()), 4),
            "recall@10_ci95": [round(float(x), 4) for x in np.percentile(hit10, [2.5, 97.5])],
            "mrr@10": round(float(np.where(r <= 10, 1 / r, 0).mean()), 4),
            "p50_ms": round(float(np.percentile(latencies, 50)), 1),
            "p99_ms": round(float(np.percentile(latencies, 99)), 1)}


def main():
    assets = load_asset_lookup("data/corpus.jsonl")
    held_out = {}
    for aid, a in assets.items():
        kept = a["captions"][:-1]
        held_out[aid] = a["captions"][-1]
        # Everything the reranker reads is rebuilt without the held-out caption.
        a.update(captions=kept, description=" | ".join(kept), tags=_extract_tags(kept))
    ids = list(assets)
    texts = [assets[i]["description"][:1000] for i in ids]
    embedder = LSAEmbedder().fit(texts)
    indexer = FAISSIndexer(dim=512)
    indexer.build(embedder.embed_texts_batch(texts), ids)
    reranker = Reranker()

    targets = np.random.default_rng(SEED).choice(ids, N_QUERIES, replace=False)
    ranks, times = {"vector_search": [], "with_reranker": []}, {"vector_search": [], "with_reranker": []}
    for target in targets:
        query = held_out[target]
        t0 = time.perf_counter()
        found = indexer.search(embedder.embed_text(query), top_k=RECALL_K)
        t1 = time.perf_counter()
        ranked = [r.asset_id for r in reranker.rerank(query, found, assets, top_k=RECALL_K)]
        t2 = time.perf_counter()
        for name, order, ms in (("vector_search", [a for a, _ in found], t1 - t0), ("with_reranker", ranked, t2 - t0)):
            ranks[name].append(order.index(target) + 1 if target in order else np.inf)
            times[name].append(ms * 1000)

    out = {"images": len(ids), "queries": N_QUERIES, "candidates": RECALL_K,
           **{k: summarise(ranks[k], times[k]) for k in ranks}}
    Path("results").mkdir(exist_ok=True)
    Path("results/known_item_eval.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
