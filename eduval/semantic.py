from collections.abc import Callable
from math import sqrt

from eduval.types import Discipline, Result, Trajectory, put

# функция векторизации текста в эмбеддинг (подаётся снаружи: ядро не тянет модель)
Embedder = Callable[[str], list[float]]


# косинусная близость двух векторов (0.0 при нулевом векторе)
def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sqrt(sum(x * x for x in a))
    nb = sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# покомпонентное среднее набора векторов (центроид профиля)
def centroid(vectors: list[list[float]]) -> list[float]:
    count = len(vectors)
    return [sum(components) / count for components in zip(*vectors, strict=True)]


# перцентиль значения в выборке (доля [0, 1]; устойчив к анизотропии косинуса)
def percentile_rank(sample: list[float], value: float) -> float:
    n = len(sample)
    if not n:
        return 0.0
    less = sum(1 for s in sample if s < value)
    equal = sum(1 for s in sample if s == value)
    return (less + 0.5 * equal) / n


# тексты дисциплин по идентификаторам (только присутствующие в каталоге и непустые)
def _texts(ids: tuple[int, ...], cat: dict[int, Discipline]) -> list[str]:
    return [cat[d].text for d in ids if d in cat and cat[d].text]


# вектор вырожден (нулевая норма): сравнивать по нему бессмысленно
def _is_zero(vec: list[float]) -> bool:
    return not any(vec)


# выборка без одного вхождения значения (исключение собственного косинуса рекомендации из пула)
def _excluding(values: list[float], value: float) -> list[float]:
    rest = list(values)
    if value in rest:
        rest.remove(value)
    return rest


# минимальный размер пула, при котором перцентиль-калибровка устойчива (иначе — сырой косинус)
_MIN_POOL = 5


# средняя близость выдачи к целевому вектору; при достаточном пуле — перцентиль-ранг (калибровка)
def _align(recs: list[str], pool: list[str], embed: Embedder, target: list[float]) -> float | None:
    if _is_zero(target):
        return None
    rec_cos = [cosine(v, target) for v in (embed(t) for t in recs) if not _is_zero(v)]
    if not rec_cos:
        return None
    pool_cos = [cosine(v, target) for v in (embed(t) for t in pool) if not _is_zero(v)]
    if len(pool_cos) < _MIN_POOL:
        return sum(rec_cos) / len(rec_cos)  # на малом пуле калибровка квантуется и неустойчива
    # каждую рекомендацию ранжируем против пула БЕЗ её собственного значения (иначе сравнение с самой собой)
    return sum(percentile_rank(_excluding(pool_cos, c), c) for c in rec_cos) / len(rec_cos)


# общее ядро согласования: пригодная выдача против целевого вектора (None без выдачи)
def _aligned(traj: Trajectory, cat: dict[int, Discipline], embed: Embedder, target: list[float]) -> float | None:
    recs = _texts(traj.recommendations, cat)
    if not recs:
        return None
    return _align(recs, _texts(traj.pool, cat), embed, target)


# семантическое согласование выдачи с профилем истории студента (None без истории/выдачи)
def align_profile(traj: Trajectory, cat: dict[int, Discipline], embed: Embedder) -> float | None:
    history = _texts(traj.history, cat)
    if not history:
        return None
    vecs = [v for v in (embed(t) for t in history) if not _is_zero(v)]
    if not vecs:
        return None
    return _aligned(traj, cat, embed, centroid(vecs))


# семантическое согласование выдачи с целями программы (None без целей/выдачи)
def align_goal(traj: Trajectory, cat: dict[int, Discipline], embed: Embedder) -> float | None:
    if not traj.goal_text:
        return None
    return _aligned(traj, cat, embed, embed(traj.goal_text))


# новизна выдачи: средняя удалённость рекомендаций от ближайшей пройденной (1 = совсем новое; None без данных)
def novelty(traj: Trajectory, cat: dict[int, Discipline], embed: Embedder) -> float | None:
    history = _texts(traj.history, cat)
    recs = _texts(traj.recommendations, cat)
    if not history or not recs:
        return None
    hist_vecs = [v for v in (embed(t) for t in history) if not _is_zero(v)]
    if not hist_vecs:
        return None
    scores = []
    for t in recs:
        vec = embed(t)
        if _is_zero(vec):
            continue  # вырожденный эмбеддинг — не выдаём ложную «максимальную новизну»
        scores.append(1.0 - max(cosine(vec, h) for h in hist_vecs))
    return sum(scores) / len(scores) if scores else None


# фабрика семантического контура: AlignGoal — дискриминатор качества, AlignProfile/Novelty — дескрипторы
def semantic_contour(embed: Embedder) -> Callable[[Trajectory, dict[int, Discipline]], Result]:
    def contour(traj: Trajectory, cat: dict[int, Discipline]) -> Result:
        result = Result()
        put(result.quality, "AlignGoal", align_goal(traj, cat, embed))
        put(result.descriptors, "AlignProfile", align_profile(traj, cat, embed))
        put(result.descriptors, "Novelty", novelty(traj, cat, embed))
        return result
    return contour
