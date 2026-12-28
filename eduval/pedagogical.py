from collections.abc import Callable

from eduval.judge import Judge, self_consistency
from eduval.types import Discipline, Result, Trajectory, prereq_names, put


# описание дисциплины для промпта: название, кредиты, пререквизиты
def _describe(disc_id: int, cat: dict[int, Discipline]) -> str:
    disc = cat.get(disc_id)
    if disc is None:
        return f"#{disc_id}"
    return f"{disc.name} ({disc.credits} ЗЕТ; пререквизиты: {prereq_names(disc, cat)})"


# промпт педагогической оценки траектории по рубрике из 4 критериев
def _build_prompt(traj: Trajectory, cat: dict[int, Discipline]) -> str:
    history = ", ".join(cat[d].name for d in traj.history if d in cat) or "нет"
    recs = "\n".join(f"- {_describe(d, cat)}" for d in traj.recommendations)
    return (
        "Ты — эксперт по учебным планам. Оцени рекомендованную траекторию выборных дисциплин.\n"
        f"Уже сдано: {history}\n"
        f"Цель программы: {traj.goal_text or 'не задана'}\n"
        f"Рекомендованные дисциплины (по порядку):\n{recs}\n\n"
        "Оцени по 4 критериям, шкала 1-10 (9-10 отлично, 7-8 хорошо, 5-6 средне, 3-4 слабо, 1-2 плохо):\n"
        "1. sequence_logic — логичность порядка относительно пререквизитов;\n"
        "2. level_fit — соответствие уровню и истории студента;\n"
        "3. load_balance — сбалансированность нагрузки ЗЕТ;\n"
        "4. edu_value — образовательная ценность для цели программы.\n"
        "Сначала кратко обоснуй, потом выставь баллы. Оценивай содержание, не объём.\n"
        'Ответь ТОЛЬКО JSON: {"criteria": {"sequence_logic": N, "level_fit": N, '
        '"load_balance": N, "edu_value": N}, "overall": N, "reason": "..."}'
    )


# строгая json-схема ответа судьи: 4 критерия (1-10) + итог + обоснование
_RUBRIC = {"type": "number", "minimum": 1, "maximum": 10}
_SCHEMA = {
    "type": "object",
    "properties": {
        "criteria": {
            "type": "object",
            "properties": {
                "sequence_logic": _RUBRIC,
                "level_fit": _RUBRIC,
                "load_balance": _RUBRIC,
                "edu_value": _RUBRIC,
            },
            "required": ["sequence_logic", "level_fit", "load_balance", "edu_value"],
            "additionalProperties": False,
        },
        "overall": _RUBRIC,
        "reason": {"type": "string"},
    },
    "required": ["criteria", "overall", "reason"],
    "additionalProperties": False,
}


# нормировка балла шкалы 1-10 в [0, 1] с ограничением диапазона (на случай ответа судьи вне шкалы)
def _norm(value: float) -> float:
    return max(0.0, min(1.0, (value - 1) / 9))


# число шкалы (не bool: True/False не считаем баллами)
def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


# оценка из ответа судьи: среднее по критериям, нормированное из шкалы 1-10 в [0, 1]
def _score(data: dict) -> float | None:
    crit = data.get("criteria")
    if isinstance(crit, dict):
        vals = [v for v in crit.values() if _is_number(v)]
        if vals:
            return _norm(sum(vals) / len(vals))
    overall = data.get("overall")
    return _norm(overall) if _is_number(overall) else None


# фабрика педагогического контура: LLM-judge по рубрике с усреднением по k прогонам
def pedagogical_contour(judge: Judge, k: int = 3) -> Callable[[Trajectory, dict[int, Discipline]], Result]:
    def contour(traj: Trajectory, cat: dict[int, Discipline]) -> Result:
        result = Result()
        put(result.quality, "Pedagogical", self_consistency(judge, _build_prompt(traj, cat), _score, k, _SCHEMA))
        return result
    return contour
