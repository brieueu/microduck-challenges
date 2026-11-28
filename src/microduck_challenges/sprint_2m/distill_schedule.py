"""Destilação que afrouxa aos poucos: imitar forte no início, o PPO assume no fim.

PpoWithExpertBc (mjlab_microduck.tasks.distill) com o peso da clonagem de comportamento
(`anchor_coef`) variando ao longo do treino, em vez de fixo:

    iteração < decay_from            -> anchor_coef_start
    decay_from .. decay_to           -> cai em linha reta até anchor_coef_end
    iteração >= decay_to             -> anchor_coef_end   (0 = só PPO; a passada nem roda)

O peso de cada iteração vai para o log como `expert_bc_coef`.
"""

from rsl_rl.algorithms import PPO

from mjlab_microduck.tasks.distill import PpoWithExpertBc


def scheduled_coef(it: int, start: float, end: float, decay_from: int, decay_to: int) -> float:
    if it <= decay_from:
        return start
    if it >= decay_to:
        return end
    frac = (it - decay_from) / max(decay_to - decay_from, 1)
    return start + (end - start) * frac


class PpoWithExpertBcDecay(PpoWithExpertBc):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._bc_iteration = 0

    def update(self) -> dict[str, float]:
        cfg = self.bc_cfg or {}
        coef = scheduled_coef(
            self._bc_iteration,
            float(cfg.get("anchor_coef_start", cfg.get("anchor_coef", 0.0))),
            float(cfg.get("anchor_coef_end", cfg.get("anchor_coef", 0.0))),
            int(cfg.get("decay_from", 0)),
            int(cfg.get("decay_to", 0)),
        )
        self._bc_iteration += 1
        if self.bc_cfg is not None:
            self.bc_cfg["anchor_coef"] = coef
        loss_dict = PPO.update(self)  # o PPO de sempre...
        if self.expert is not None and coef > 0.0:
            loss_dict.update(self._bc_update())  # ...e a destilação, com o peso desta iteração
        loss_dict["expert_bc_coef"] = coef
        return loss_dict
