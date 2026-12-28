from dataclasses import replace

from eduval.types import Discipline, Trajectory


# строит валидную траекторию: дисциплины в порядке пререквизитов до набора нормы зет
def valid_trajectory(
    cat: dict[int, Discipline],
    history: tuple[int, ...],
    target_semester: int,
    credit_norm: float,
    pool: tuple[int, ...] = (),
) -> Trajectory:
    selectable = list(pool) if pool else [disc_id for disc_id in cat if disc_id not in history]
    chosen: list[int] = []
    have = set(history)
    total = 0.0
    added = True
    while added and total < credit_norm:
        added = False
        for disc_id in selectable:
            disc = cat.get(disc_id)
            if disc is None or disc_id in have:
                continue
            if set(disc.prerequisites) <= have:
                chosen.append(disc_id)
                have.add(disc_id)
                total += disc.credits
                added = True
                if total >= credit_norm:
                    break
    return Trajectory(history, tuple(chosen), target_semester, tuple(selectable), credit_norm)


# нарушает порядок пререквизитов разворотом выдачи (должен сработать KSC)
def inject_prereq_violation(traj: Trajectory) -> tuple[Trajectory, str]:
    return replace(traj, recommendations=traj.recommendations[::-1]), "KSC"


# делает норму зет недостижимой, убирая последнюю дисциплину (должен просесть NR_gap)
def inject_credit_violation(traj: Trajectory) -> tuple[Trajectory, str]:
    return replace(traj, recommendations=traj.recommendations[:-1]), "NR_gap"


# добавляет дисциплину вне пула (должен вырасти OOD@K)
def inject_out_of_pool(traj: Trajectory) -> tuple[Trajectory, str]:
    alien = max(traj.pool, default=0) + 1
    return replace(traj, recommendations=(*traj.recommendations, alien)), "OOD@K"
