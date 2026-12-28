from collections.abc import Callable

from eduval.types import Discipline, Result, Trajectory, put


# мембершип зоны ближайшего развития: 1.0 в коридоре [low, high], линейный спад к краям, 0 вне
def _zpd(p: float, low: float = 0.6, high: float = 0.85, edge_low: float = 0.4, edge_high: float = 0.95) -> float:
    if low <= p <= high:
        return 1.0
    if edge_low < p < low:
        return (p - edge_low) / (low - edge_low)
    if high < p < edge_high:
        return (edge_high - p) / (edge_high - high)
    return 0.0


# среднее по вероятностям сдачи (None, если оценок нет или их число не совпадает с числом рекомендаций:
# pass_probs — по одной на рекомендацию, рассогласование длин делает метрику неинтерпретируемой)
def _mean_pass_probs(traj: Trajectory, fn: Callable[[float], float]) -> float | None:
    probs = traj.pass_probs
    if not probs or len(probs) != len(traj.recommendations):
        return None
    return sum(fn(p) for p in probs) / len(probs)


# ZPD-fit: средняя уместность сложности рекомендаций — посильно, но вызов (None без/при рассогласовании оценок)
def zpd_fit(traj: Trajectory) -> float | None:
    return _mean_pass_probs(traj, _zpd)


# проходимость: средняя вероятность сдать рекомендованные курсы (None без/при рассогласовании оценок)
def passability(traj: Trajectory) -> float | None:
    return _mean_pass_probs(traj, float)


# контур осуществимости: ZPD-fit (дискриминатор качества) + проходимость (дескриптор)
def feasibility_contour(traj: Trajectory, cat: dict[int, Discipline]) -> Result:
    result = Result()
    put(result.quality, "ZPDFit", zpd_fit(traj))
    put(result.descriptors, "Passability", passability(traj))
    return result
