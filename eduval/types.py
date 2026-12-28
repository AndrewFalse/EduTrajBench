from dataclasses import dataclass, field


# дисциплина с метаданными учебного плана
@dataclass
class Discipline:
    disc_id: int
    name: str = ""
    text: str = ""
    credits: float = 0.0
    prerequisites: tuple[int, ...] = ()
    semesters: tuple[int, ...] = ()


# оцениваемая траектория и её контекст
@dataclass
class Trajectory:
    history: tuple[int, ...]
    recommendations: tuple[int, ...]
    target_semester: int
    pool: tuple[int, ...] = ()
    credit_norm: float = 0.0
    goal_text: str = ""
    rationale: str = ""
    pass_probs: tuple[float, ...] = ()


# результат оценки траектории по ролям метрик:
# gate — жёсткий критерий допустимости (читается valid()); quality — непрерывный дискриминатор
# качества; descriptor — диагностический показатель без влияния на допустимость
@dataclass
class Result:
    gates: dict[str, float] = field(default_factory=dict)
    quality: dict[str, float] = field(default_factory=dict)
    descriptors: dict[str, float] = field(default_factory=dict)

    # все метрики одним словарём
    def all_metrics(self) -> dict[str, float]:
        return {**self.gates, **self.quality, **self.descriptors}


# положить метрику в её роль, пропустив неприменимое значение (None)
def put(target: dict[str, float], name: str, value: float | None) -> None:
    if value is not None:
        target[name] = value


# имена пререквизитов дисциплины по каталогу (или "нет")
def prereq_names(disc: Discipline, cat: dict[int, Discipline]) -> str:
    return ", ".join(cat[p].name for p in disc.prerequisites if p in cat) or "нет"
