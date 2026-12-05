def hit_at_k(retrieved_pages: list[int], gold_pages: list[int], k: int = 5) -> bool:
    return bool(set(retrieved_pages[:k]) & set(gold_pages))


def reciprocal_rank(retrieved_pages: list[int], gold_pages: list[int]) -> float:
    gold = set(gold_pages)
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in gold:
            return 1.0 / rank
    return 0.0


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
