import json
from collections.abc import Callable
from typing import Protocol


# судья: (промпт, опц. JSON-схема ответа) -> текст ответа модели (внедряется снаружи)
class Judge(Protocol):
    def __call__(self, prompt: str, schema: dict | None = None) -> str: ...


# извлекатель числовой оценки из разобранного ответа судьи
Scorer = Callable[[dict], float | None]


# устойчивый разбор JSON из ответа модели: пробует весь текст, затем сбалансированные { ... } блоки
# (с учётом скобок внутри строк), возвращает первый валидный объект — иначе пустой dict
def extract_json(text: str) -> dict:
    text = text.strip()
    blocks: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                blocks.append(text[start : i + 1])
    for candidate in (text, *blocks):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


# self-consistency: усреднить оценку судьи по k прогонам (None, если ни один не дал числа)
def self_consistency(judge: Judge, prompt: str, scorer: Scorer, k: int = 3, schema: dict | None = None) -> float | None:
    scores = []
    for _ in range(k):
        value = scorer(extract_json(judge(prompt, schema)))
        if value is not None:
            scores.append(value)
    return sum(scores) / len(scores) if scores else None
