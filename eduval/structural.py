from eduval.types import Discipline, Result, Trajectory, put


# каталог дисциплин по идентификатору
def catalog(disciplines: list[Discipline]) -> dict[int, Discipline]:
    return {d.disc_id: d for d in disciplines}


# размер выдачи: число рекомендованных дисциплин (технический дескриптор, не метрика качества)
def list_size(traj: Trajectory) -> float:
    return float(len(traj.recommendations))


# доля рекомендаций с удовлетворёнными пререквизитами (None при отсутствии дисциплин с пререквизитами)
def ksc(traj: Trajectory, cat: dict[int, Discipline]) -> float | None:
    available = set(traj.history)
    satisfied = 0
    total = 0
    for disc_id in traj.recommendations:
        prereqs = set(cat[disc_id].prerequisites) if disc_id in cat else set()
        if prereqs:
            total += 1
            if prereqs <= available:
                satisfied += 1
        available.add(disc_id)
    return satisfied / total if total else None


# суммарные зет рекомендованных дисциплин
def recommended_credits(traj: Trajectory, cat: dict[int, Discipline]) -> float:
    return sum(cat[disc_id].credits for disc_id in traj.recommendations if disc_id in cat)


# абсолютное отклонение нагрузки от нормы зет (None, если норма не задана — метрика неприменима)
def _credit_deviation(traj: Trajectory, cat: dict[int, Discipline]) -> float | None:
    if traj.credit_norm <= 0:
        return None
    return abs(recommended_credits(traj, cat) - traj.credit_norm)


# близость нагрузки к норме зет: непрерывный gap в [0, 1] (None при незаданной норме)
def nr_gap(traj: Trajectory, cat: dict[int, Discipline]) -> float | None:
    dev = _credit_deviation(traj, cat)
    return None if dev is None else max(0.0, 1.0 - dev / traj.credit_norm)


# градуированный гейт нормы зет по ОТНОСИТЕЛЬНОМУ отклонению: 1.0 отлично, 0.5 хорошо, 0.0 нет
# (None при незаданной норме). Пороги в долях нормы, поэтому 3 зет недобора при норме 9 — это «нет», а не «хорошо»
def nr_tier(traj: Trajectory, cat: dict[int, Discipline], excellent: float = 0.1, good: float = 0.2) -> float | None:
    dev = _credit_deviation(traj, cat)
    if dev is None:
        return None
    rel = dev / traj.credit_norm
    if rel <= excellent:
        return 1.0
    return 0.5 if rel <= good else 0.0


# доля рекомендаций вне пула выборных дисциплин (out-of-pool rate, 0 — все в пуле; None при пустом пуле)
def ood_k(traj: Trajectory) -> float | None:
    if not traj.pool or not traj.recommendations:
        return None
    pool = set(traj.pool)
    return sum(1 for disc_id in traj.recommendations if disc_id not in pool) / len(traj.recommendations)


# структурный контур: раскладывает структурные метрики по ролям (гейты, дескрипторы)
def structural(traj: Trajectory, cat: dict[int, Discipline]) -> Result:
    result = Result()
    put(result.gates, "NR_tier", nr_tier(traj, cat))
    put(result.gates, "KSC", ksc(traj, cat))
    put(result.gates, "OOD@K", ood_k(traj))
    put(result.descriptors, "ListSize", list_size(traj))
    put(result.descriptors, "NR_gap", nr_gap(traj, cat))
    return result
