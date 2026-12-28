from math import inf, sqrt
from statistics import fmean, variance

from eduval.types import Result


# доля межгрупповой дисперсии (eta-squared одностороннего ANOVA): различает ли метрика группы [0, 1]
def eta_squared(groups: list[list[float]]) -> float:
    flat = [x for g in groups for x in g]
    if len(flat) < 2:
        return 0.0
    grand = fmean(flat)
    ss_total = sum((x - grand) ** 2 for x in flat)
    ss_between = sum(len(g) * (fmean(g) - grand) ** 2 for g in groups if g)
    return ss_between / ss_total if ss_total else 0.0


# стандартизованная разность средних двух групп (Cohen's d на объединённом отклонении).
# нулевой внутригрупповой разброс при разных средних — идеальное разделение (эффект бесконечен),
# а не нулевой: иначе лучший возможный дискриминатор ошибочно получал бы d=0
def cohens_d(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = sqrt(((len(a) - 1) * variance(a) + (len(b) - 1) * variance(b)) / (len(a) + len(b) - 2))
    diff = fmean(a) - fmean(b)
    if pooled:
        return diff / pooled
    if diff == 0:
        return 0.0
    return inf if diff > 0 else -inf


# метрика насыщена: разброс значений практически нулевой (почти константа — не различает модели).
# порог — по размаху (max-min), а не по абсолютной дисперсии: для шкалы [0, 1] реальный зазор ~0.01
# между моделями не должен считаться насыщением
def saturated(values: list[float], threshold: float = 1e-3) -> bool:
    if len(values) < 2:
        return True
    return (max(values) - min(values)) < threshold


# корреляция Пирсона двух метрик (|r| > 0.85 — кандидаты на дублирование/слияние)
def pearson(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    mx, my = fmean(x), fmean(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sx = sqrt(sum((a - mx) ** 2 for a in x))
    sy = sqrt(sum((b - my) ** 2 for b in y))
    return cov / (sx * sy) if sx and sy else 0.0


# значения метрики из списка результатов прогона (пропуск результатов без этой метрики)
def collect(results: list[Result], metric: str) -> list[float]:
    out = []
    for r in results:
        metrics = r.all_metrics()
        if metric in metrics:
            out.append(metrics[metric])
    return out


# вердикт дискриминативности метрики по выборкам {модель: [значения]}: критерии eta^2 + Cohen's d + насыщение
def discriminative(samples: dict[str, list[float]]) -> dict[str, float]:
    groups = list(samples.values())
    flat = [x for g in groups for x in g]
    eta = eta_squared(groups)
    models = list(samples)
    pairs = [abs(cohens_d(samples[a], samples[b])) for i, a in enumerate(models) for b in models[i + 1:]]
    max_d = max(pairs, default=0.0)
    sat = saturated(flat)
    return {
        "eta_squared": eta,
        "max_cohens_d": max_d,
        "saturated": float(sat),
        "discriminative": float(eta >= 0.06 and max_d >= 0.5 and not sat),
    }
