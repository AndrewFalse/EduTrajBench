from collections.abc import Callable

from eduval.judge import Judge, extract_json
from eduval.types import Discipline, Result, Trajectory, prereq_names, put


# факты о рекомендованных дисциплинах — контекст для проверки утверждений
def _context(traj: Trajectory, cat: dict[int, Discipline]) -> str:
    lines = []
    for disc_id in traj.recommendations:
        disc = cat.get(disc_id)
        if disc is None:
            continue
        lines.append(f"{disc.name}: {disc.credits} ЗЕТ; пререквизиты: {prereq_names(disc, cat)}; {disc.text}")
    return "\n".join(lines)


# промпт извлечения атомарных утверждений из обоснования
def _extract_prompt(rationale: str) -> str:
    return (
        "Разбей обоснование на атомарные проверяемые утверждения. Каждое — самодостаточное, без местоимений.\n"
        f"Обоснование: {rationale}\n"
        'Ответь ТОЛЬКО JSON: {"statements": ["...", "..."]}'
    )


# промпт проверки утверждений строго по фактам каталога
def _verify_prompt(context: str, statements: list[str]) -> str:
    listed = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(statements))
    return (
        "Проверь утверждения СТРОГО по контексту. verdict=1 если утверждение следует из контекста, иначе 0.\n"
        f"Контекст:\n{context}\n"
        f"Утверждения:\n{listed}\n"
        'Ответь ТОЛЬКО JSON: {"verdicts": [{"verdict": 0}, {"verdict": 1}]}'
    )


# строгая json-схема извлечения атомарных утверждений
_EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {"statements": {"type": "array", "items": {"type": "string"}}},
    "required": ["statements"],
    "additionalProperties": False,
}

# строгая json-схема проверки утверждений по контексту
_VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"statement": {"type": "string"}, "verdict": {"type": "integer"}},
                "required": ["statement", "verdict"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


# вызвать судью и вернуть валидный непустой список по ключу (или None)
def _judge_list(judge: Judge, prompt: str, schema: dict, key: str) -> list | None:
    data = extract_json(judge(prompt, schema)).get(key)
    return data if isinstance(data, list) and data else None


# доля подтверждённых каталогом утверждений обоснования (None без обоснования/утверждений).
# знаменатель — число ИЗВЛЕЧЁННЫХ утверждений, а не возвращённых судьёй вердиктов: иначе пропущенные
# судьёй утверждения молча выпали бы из знаменателя и завысили бы фактологичность
def faithful(traj: Trajectory, cat: dict[int, Discipline], judge: Judge) -> float | None:
    if not traj.rationale:
        return None
    statements = _judge_list(judge, _extract_prompt(traj.rationale), _EXTRACT_SCHEMA, "statements")
    if statements is None:
        return None
    verdicts = _judge_list(judge, _verify_prompt(_context(traj, cat), statements), _VERIFY_SCHEMA, "verdicts")
    if verdicts is None:
        return None
    aligned = verdicts[: len(statements)]
    confirmed = sum(1 for v in aligned if isinstance(v, dict) and v.get("verdict") == 1)
    return confirmed / len(statements)


# фабрика faithful-контура: фактологичность обоснования по данным каталога
def faithful_contour(judge: Judge) -> Callable[[Trajectory, dict[int, Discipline]], Result]:
    def contour(traj: Trajectory, cat: dict[int, Discipline]) -> Result:
        result = Result()
        put(result.quality, "Faithful", faithful(traj, cat, judge))
        return result
    return contour
