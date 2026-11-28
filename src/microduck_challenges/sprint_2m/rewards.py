"""The sprint's own reward terms: an aggressive running recipe.

Each term returns a value whose weight is the knob that sets it (challenge.toml): the
penalties return negative values, so every knob stays a positive number in the workshop.

- forward_speed: metres per second along the heading, up to the command. Linear, so it
  still pays to go faster when the duck is far below the command (track_linear_velocity's
  Gaussian gives almost nothing there).
- lean_upright: replaces `upright`. Rewards a forward trunk pitch that grows with the
  command (0 deg standing, `lean_deg` at `full_lean_speed` and above) and no roll.
- double_support: -1 on every step both feet are on the ground while running.
- overstride: at each touchdown while running, how far the foot lands ahead of the trunk
  beyond `max_reach`, in units of `max_reach`.
- head_tracking_gated / head_bias_gated: the head-pose terms of mjlab_microduck, scaled by
  `running_scale` while running (command above `running_threshold`): 0 frees the head to
  pitch wherever helps the run, 1 keeps it on the command as before. Walking and standing
  are unchanged.
"""

import math

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab_microduck.tasks import mdp as microduck_mdp


def _heading(quat: torch.Tensor) -> torch.Tensor:
    """Unit (x, y) of the trunk's yaw, from a (N, 4) [w, x, y, z] quaternion."""
    w, x, y, z = quat.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)


def _forward_command(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    return env.command_manager.get_command(command_name)[:, 0]


def forward_speed(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    v_fwd = (asset.data.root_link_lin_vel_w[:, :2] * _heading(asset.data.root_link_quat_w)).sum(-1)
    vx_cmd = _forward_command(env, command_name)
    reward = torch.minimum(v_fwd.clamp(min=0.0), vx_cmd.clamp(min=0.0))
    return reward * (vx_cmd > command_threshold).float()


def lean_upright(
    env: ManagerBasedRlEnv,
    lean_deg: float = 12.0,
    full_lean_speed: float = 1.2,
    std: float = math.sqrt(0.1),
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    g = asset.data.projected_gravity_b  # world down in the trunk frame
    pitch = torch.atan2(g[:, 0], -g[:, 2])  # + = trunk leaning forward (nose down)
    roll = torch.atan2(g[:, 1], -g[:, 2])
    share = (_forward_command(env, command_name) / full_lean_speed).clamp(0.0, 1.0)
    target = math.radians(lean_deg) * share
    return torch.exp(-((pitch - target) ** 2 + roll**2) / std**2)


def double_support(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    running_threshold: float = 0.6,
) -> torch.Tensor:
    found = env.scene.sensors[sensor_name].data.found
    if found.dim() > 2:
        found = found.sum(dim=-1)
    both = (found[:, :2] > 0).all(dim=1).float()
    running = (_forward_command(env, command_name) > running_threshold).float()
    return -both * running


def overstride(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    max_reach: float = 0.05,
    command_name: str = "twist",
    running_threshold: float = 0.6,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_name]
    touchdown = sensor.compute_first_contact(env.step_dt)[:, :2].float()  # (N, 2) left, right
    feet = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # (N, 2, 2) left, right
    trunk = asset.data.root_com_pos_w[:, None, :2]
    reach = ((feet - trunk) * _heading(asset.data.root_link_quat_w)[:, None, :]).sum(-1)
    excess = (reach - max_reach).clamp(min=0.0) / max_reach
    running = (_forward_command(env, command_name) > running_threshold).float()
    return -(excess * touchdown).sum(dim=1) * running


def _running_gate(env: ManagerBasedRlEnv, running_scale: float, running_threshold: float,
                  twist_name: str = "twist") -> torch.Tensor:
    running = _forward_command(env, twist_name) > running_threshold
    return torch.where(running, torch.full_like(running, running_scale, dtype=torch.float32),
                       torch.ones_like(running, dtype=torch.float32))


def head_tracking_gated(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    std: float = 0.5,
    running_scale: float = 1.0,
    running_threshold: float = 0.6,
) -> torch.Tensor:
    reward = microduck_mdp.head_pose_tracking(env, command_name=command_name, std=std)
    return reward * _running_gate(env, running_scale, running_threshold)


def head_bias_gated(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    tau_s: float = 1.0,
    running_scale: float = 1.0,
    running_threshold: float = 0.6,
) -> torch.Tensor:
    penalty = microduck_mdp.head_pose_bias_penalty(env, command_name=command_name, tau_s=tau_s)
    return penalty * _running_gate(env, running_scale, running_threshold)


# --- Arrancada e passada longa (a partir da análise do quicksilver-v5) -------------------------
# O líder corre com o tronco a ~5-14° (como o nosso), mas com o pescoço jogado ~80° para frente,
# passos de ~30 cm (o dobro dos nossos, na mesma cadência) e já sai a ~1,6 m/s quando o relógio
# começa. Os termos abaixo pedem isso ao PPO; nenhum deles diz exatamente como fazer.


def neck_forward(
    env: ManagerBasedRlEnv,
    angle_deg: float = 70.0,
    std: float = 0.35,
    running_threshold: float = 0.6,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=("neck_pitch",)),
) -> torch.Tensor:
    """Correndo, o pescoço a `angle_deg` à frente/abaixo da pose STAND (neck_pitch negativo leva
    o bico para frente e para baixo). Vale desde o primeiro passo: o comando é um só por episódio."""
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    rel = (asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]).squeeze(-1)
    target = -math.radians(angle_deg)
    running = (_forward_command(env, command_name) > running_threshold).float()
    return torch.exp(-((rel - target) ** 2) / std**2) * running


def stride_length(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    unit_m: float = 0.1,
    cap_m: float = 0.45,
    running_threshold: float = 0.6,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """A cada pisada, quanto o tronco avançou desde a pisada anterior (em unidades de `unit_m`,
    até `cap_m`). Na mesma cadência, passo mais longo = mais rápido: premia saltar, não picar."""
    asset = env.scene[asset_cfg.name]
    pos = asset.data.root_link_pos_w[:, :2]
    if not hasattr(env, "_stride_last") or env._stride_last.shape[0] != env.num_envs:
        env._stride_last = pos.clone()
    just_reset = (env.episode_length_buf <= 1).unsqueeze(-1)
    env._stride_last = torch.where(just_reset, pos, env._stride_last)
    touchdown = env.scene.sensors[sensor_name].compute_first_contact(env.step_dt)[:, :2].any(dim=1)
    advance = ((pos - env._stride_last) * _heading(asset.data.root_link_quat_w)).sum(-1)
    reward = advance.clamp(0.0, cap_m) / unit_m * touchdown.float()
    env._stride_last = torch.where(touchdown.unsqueeze(-1), pos, env._stride_last)
    running = (_forward_command(env, command_name) > running_threshold).float()
    return reward * running


def launch_speed(
    env: ManagerBasedRlEnv,
    launch_s: float = 1.0,
    cap: float = 3.0,
    running_threshold: float = 0.6,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Velocidade para frente (até `cap`, sem limite do comando) só no primeiro `launch_s` de cada
    episódio, que sempre começa parado na pose STAND: paga a arrancada."""
    asset = env.scene[asset_cfg.name]
    v_fwd = (asset.data.root_link_lin_vel_w[:, :2] * _heading(asset.data.root_link_quat_w)).sum(-1)
    early = (env.episode_length_buf.float() * env.step_dt < launch_s).float()
    running = (_forward_command(env, command_name) > running_threshold).float()
    return v_fwd.clamp(0.0, cap) * early * running
