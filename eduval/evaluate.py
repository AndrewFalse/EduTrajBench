from collections.abc import Callable

from eduval.faithful import faithful_contour
from eduval.feasibility import feasibility_contour
from eduval.graph import graph_metrics
from eduval.judge import Judge
from eduval.pedagogical import pedagogical_contour
from eduval.semantic import Embedder, semantic_contour
from eduval.structural import structural
from eduval.types import Discipline, Result, Trajectory

Contour = Callable[[Trajectory, dict[int, Discipline]], Result]


# дефолт ничем внешним не пользуется: только символьные контуры (structural, graph).
# семантический, осуществимости и LLM-судейские контуры требуют эмбеддера/судьи и собираются build_contours().
DEFAULT_CONTOURS: tuple[Contour, ...] = (structural, graph_metrics)


# собрать полный набор контуров под доступные зависимости (эмбеддер и судья опциональны)
def build_contours(embed: Embedder | None = None, judge: Judge | None = None, judge_k: int = 3) -> tuple[Contour, ...]:
    contours: list[Contour] = [structural, graph_metrics, feasibility_contour]
    if embed is not None:
        contours.append(semantic_contour(embed))
    if judge is not None:
        contours.append(pedagogical_contour(judge, k=judge_k))
        contours.append(faithful_contour(judge))
    return tuple(contours)


# многоконтурная оценка траектории: прогон по всем контурам с объединением метрик по ролям
def evaluate(traj: Trajectory, cat: dict[int, Discipline], contours: tuple[Contour, ...] = DEFAULT_CONTOURS) -> Result:
    result = Result()
    for contour in contours:
        part = contour(traj, cat)
        result.gates.update(part.gates)
        result.quality.update(part.quality)
        result.descriptors.update(part.descriptors)
    return result


# траектория проходит все жёсткие гейты: пререквизиты, норма зет, отсутствие выхода за пул.
# отсутствующий гейт = метрика неприменима к траектории и трактуется как пройденная (конвенция None→omit)
def valid(result: Result) -> bool:
    gates = result.gates
    return gates.get("KSC", 1.0) >= 1.0 and gates.get("NR_tier", 1.0) >= 0.5 and gates.get("OOD@K", 0.0) <= 0.0
