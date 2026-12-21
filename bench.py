"""Scaling benchmark: memory and latency of the index as the corpus grows.

    python bench.py --docs 3000

Documents are built from a fixed vocabulary so that every document is unique —
otherwise hit@1 says nothing about the index.
"""

from __future__ import annotations

import argparse
import random
import tempfile
import time
from pathlib import Path

import numpy as np

from kroha.agent import Agent

DATA = Path(__file__).resolve().parent / "data"


def vocabulary() -> list[str]:
    words: set[str] = set()
    for path in sorted(DATA.glob("*.txt")):
        for word in path.read_text(encoding="utf-8").lower().split():
            clean = word.strip(".,:;!?()[]«»—")
            if len(clean) > 4 and clean.isalpha():
                words.add(clean)
    return sorted(words)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=3000)
    parser.add_argument("--queries", type=int, default=50)
    args = parser.parse_args()

    words = vocabulary()
    rng = random.Random(0)
    corpus = [" ".join(rng.choices(words, k=rng.randint(40, 70))) for _ in range(args.docs)]

    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(Path(tmp) / "bench")
        t0 = time.perf_counter()
        for text in corpus:
            agent.learn(text, source="synthetic")
        t_learn = time.perf_counter() - t0

        t0 = time.perf_counter()
        stats = agent.train()
        t_train = time.perf_counter() - t0

        picks = rng.sample(range(len(corpus)), min(args.queries, len(corpus)))
        latencies, hits = [], 0
        for idx in picks:
            question = " ".join(corpus[idx].split(" ")[:12])
            t0 = time.perf_counter()
            result = agent.ask(question, allow_network=False)
            latencies.append((time.perf_counter() - t0) * 1000)
            hits += bool(result["docs"]) and result["docs"][0]["idx"] == idx

        # Pure index scan, without question embedding and sentence scoring.
        qv = agent.embed("пример вопроса про память и квантование")
        t0 = time.perf_counter()
        for _ in range(20):
            agent.pq.search(qv, agent.bank.codes, topn=128)
        scan_ms = (time.perf_counter() - t0) / 20 * 1000

        per_doc = stats["index_bytes"] / len(corpus)
        models_kb = sum(stats["model_bytes"].values()) / 1024
        median = float(np.median(latencies))

        print(f"документов:               {len(corpus)}")
        print(f"индекс:                   {stats['index_bytes'] / 1024:.1f} КБ ({per_doc:.0f} Б/док)")
        print(f"модели (фикс. размер):    {models_kb:.0f} КБ {stats['model_bytes']}")
        print(f"векторы float32:          {len(corpus) * 256 * 4 / 1024:.0f} КБ (удаляются после обучения)")
        print(f"приём текстов:            {t_learn:.2f} c ({t_learn / len(corpus) * 1000:.2f} мс/док)")
        print(f"тренировка на устройстве: {t_train:.1f} c")
        print(f"ответ целиком:            медиана {median:.1f} мс, p95 {np.percentile(latencies, 95):.1f} мс")
        print(f"только поиск по индексу:  {scan_ms:.2f} мс на {len(corpus)} док.")
        print(f"попадание в топ-1:        {hits}/{len(picks)}")
        print("масштабирование (линейный перебор кодов):")
        for scale in (10_000, 100_000, 1_000_000):
            print(
                f"  {scale:>9} док.: индекс {scale * per_doc / 1024 / 1024:5.1f} МБ, "
                f"поиск ≈ {scan_ms * scale / len(corpus):5.0f} мс, модели {models_kb / 1024:.1f} МБ"
            )


if __name__ == "__main__":
    main()
