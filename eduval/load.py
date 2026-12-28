import json

from eduval.structural import catalog
from eduval.types import Discipline, Trajectory


# дисциплина из словаря (типы приводятся к объявленным: id/пререквизиты — int, кредиты — float)
def discipline_from_dict(data: dict) -> Discipline:
    return Discipline(
        disc_id=int(data["disc_id"]),
        name=data.get("name", ""),
        text=data.get("text", ""),
        credits=float(data.get("credits", 0.0)),
        prerequisites=tuple(int(p) for p in data.get("prerequisites", ())),
        semesters=tuple(int(s) for s in data.get("semesters", ())),
    )


# траектория из словаря (обязательны recommendations и target_semester; остальные поля опциональны)
def trajectory_from_dict(data: dict) -> Trajectory:
    return Trajectory(
        history=tuple(int(d) for d in data.get("history", ())),
        recommendations=tuple(int(d) for d in data["recommendations"]),
        target_semester=int(data["target_semester"]),
        pool=tuple(int(d) for d in data.get("pool", ())),
        credit_norm=float(data.get("credit_norm", 0.0)),
        goal_text=data.get("goal_text", ""),
        rationale=data.get("rationale", ""),
        pass_probs=tuple(float(p) for p in data.get("pass_probs", ())),
    )


# загрузка каталога и траектории из json-файла {"catalog": [...], "trajectory": {...}}
def load_json(path: str) -> tuple[dict[int, Discipline], Trajectory]:
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    return catalog([discipline_from_dict(x) for x in data["catalog"]]), trajectory_from_dict(data["trajectory"])
