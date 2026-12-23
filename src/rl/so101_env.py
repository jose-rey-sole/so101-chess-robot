"""Small, camera-free SO-101 joint-goal task for validating the RL setup.

The robot USD and actuator values come from LeIsaac v0.4.0 (Apache-2.0).
This is a simulation exercise; it does not connect to physical motors.
"""
from pathlib import Path

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

USD = Path(__file__).parent / "leisaac/assets/robots/so101_follower.usd"


@configclass
class SO101EnvCfg(DirectRLEnvCfg):
    decimation = 4
    episode_length_s = 5.0
    action_space = 6
    observation_space = 18
    state_space = 0
    sim = sim_utils.SimulationCfg(dt=1 / 120, render_interval=4)
    scene = InteractiveSceneCfg(num_envs=32, env_spacing=1.5, replicate_physics=True)
    robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(USD),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True, enabled_self_collisions=True,
                solver_position_iteration_count=4, solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.05), rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={".*": 0.0},
        ),
        actuators={"arm": ImplicitActuatorCfg(
            joint_names_expr=[".*"], effort_limit_sim=10.0,
            velocity_limit_sim=10.0, stiffness=17.8, damping=0.6,
        )},
    )


class SO101Env(DirectRLEnv):
    cfg: SO101EnvCfg

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.goal = torch.zeros((self.num_envs, 6), device=self.device)
        self.actions = torch.zeros_like(self.goal)
        self.targets = torch.zeros_like(self.goal)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        light = sim_utils.DomeLightCfg(intensity=2000.0)
        light.func("/World/Light", light)

    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-1, 1)
        limits = self.robot.data.soft_joint_pos_limits
        self.targets = (self.robot.data.joint_pos + 0.08 * self.actions).clamp(
            limits[..., 0], limits[..., 1]
        )

    def _apply_action(self):
        self.robot.set_joint_position_target(self.targets)

    def _get_observations(self):
        return {"policy": torch.cat((
            self.robot.data.joint_pos,
            0.1 * self.robot.data.joint_vel,
            self.goal - self.robot.data.joint_pos,
        ), dim=-1)}

    def _get_rewards(self):
        error = (self.goal - self.robot.data.joint_pos).square().mean(dim=-1)
        return torch.exp(-4.0 * error) - 0.002 * self.actions.square().sum(dim=-1)

    def _get_dones(self):
        return (
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            self.episode_length_buf >= self.max_episode_length - 1,
        )

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        q = self.robot.data.default_joint_pos[env_ids].clone()
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        # Small reachable targets around the default pose, within USD joint limits.
        self.goal[env_ids] = (q + 0.3 * (2 * torch.rand_like(q) - 1)).clamp(
            limits[..., 0] + 0.02, limits[..., 1] - 0.02
        )
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)

