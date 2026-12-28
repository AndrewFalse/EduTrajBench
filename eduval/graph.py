from eduval.types import Discipline, Result, Trajectory


# граф зависимостей: пререквизит -> дисциплины, которые его требуют
def dependents(cat: dict[int, Discipline]) -> dict[int, list[int]]:
    adj: dict[int, list[int]] = {}
    for disc in cat.values():
        for prereq in disc.prerequisites:
            adj.setdefault(prereq, []).append(disc.disc_id)
    return adj


# граф пререквизитов: дисциплина -> её прямые пререквизиты
def prerequisites(cat: dict[int, Discipline]) -> dict[int, list[int]]:
    return {disc.disc_id: list(disc.prerequisites) for disc in cat.values()}


# blocking factor Хайлемана: число дисциплин, которые узел открывает дальше по графу
def blocking_factor(disc_id: int, down_adj: dict[int, list[int]]) -> int:
    seen: set[int] = set()
    stack = list(down_adj.get(disc_id, ()))
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(down_adj.get(node, ()))
    return len(seen)


# число вершин в длиннейшей цепочке от узла в одном направлении (мемоизация + защита от циклов)
def _depth(node: int, adj: dict[int, list[int]], memo: dict[int, int], visiting: set[int] | None = None) -> int:
    if node in memo:
        return memo[node]
    if visiting is None:
        visiting = set()
    if node in visiting:
        return 0  # обратное ребро: цикл в пререквизитах — обрываем рекурсию, глубина 0
    visiting.add(node)
    depth = 1 + max((_depth(child, adj, memo, visiting) for child in adj.get(node, ())), default=0)
    visiting.discard(node)
    memo[node] = depth
    return depth


# delay factor Хайлемана: число вершин в длиннейшем пути через узел (пререквизиты до + зависимые после)
def delay(disc_id: int, down_adj: dict[int, list[int]], up_adj: dict[int, list[int]]) -> int:
    return _depth(disc_id, down_adj, {}) + _depth(disc_id, up_adj, {}) - 1


# графовый контур-дескриптор: средние blocking factor и delay по выданным дисциплинам.
# рекомендации вне каталога отбрасываются, чтобы неизвестные id не искажали средние
def graph_metrics(traj: Trajectory, cat: dict[int, Discipline]) -> Result:
    recs = [disc_id for disc_id in traj.recommendations if disc_id in cat]
    if not recs:
        return Result()
    down_adj = dependents(cat)
    up_adj = prerequisites(cat)
    count = len(recs)
    blocking = sum(blocking_factor(disc_id, down_adj) for disc_id in recs)
    delays = sum(delay(disc_id, down_adj, up_adj) for disc_id in recs)
    return Result(descriptors={"BlockingFactor": blocking / count, "Delay": delays / count})
