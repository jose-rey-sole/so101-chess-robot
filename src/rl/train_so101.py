"""Train PPO in the small SO-101 joint-goal simulation."""
import argparse
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--iterations", type=int, default=300)
parser.add_argument("--checkpoint", type=Path, help="Resume a saved model")
parser.add_argument("--play", action="store_true", help="Evaluate --checkpoint for 600 steps")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.play and args.checkpoint is None:
    parser.error("--play requires --checkpoint")
launcher = AppLauncher(args)
app = launcher.app

import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper, RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg,
)
from so101_env import SO101Env, SO101EnvCfg


def main():
    torch.set_num_threads(4)
    cfg = SO101EnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device or "cuda:0"
    cfg.seed = 42
    cfg.viewer.eye = (0.8, 0.8, 0.6)
    cfg.viewer.lookat = (0.0, 0.0, 0.2)
    env = SO101Env(cfg)
    try:
        env = RslRlVecEnvWrapper(env, clip_actions=1.0)
        agent = RslRlOnPolicyRunnerCfg(
            seed=42, device=cfg.sim.device,
            obs_groups={"policy": ["policy"], "critic": ["policy"]},
            num_steps_per_env=24, max_iterations=args.iterations,
            save_interval=50, experiment_name="so101_joint_goal",
            policy=RslRlPpoActorCriticCfg(
                init_noise_std=0.5, actor_obs_normalization=True,
                critic_obs_normalization=True, actor_hidden_dims=[128, 128],
                critic_hidden_dims=[128, 128], activation="elu",
            ),
            algorithm=RslRlPpoAlgorithmCfg(
                value_loss_coef=1.0, use_clipped_value_loss=True,
                clip_param=0.2, entropy_coef=0.005,
                num_learning_epochs=5, num_mini_batches=4,
                learning_rate=0.001, schedule="adaptive", gamma=0.99,
                lam=0.95, desired_kl=0.01, max_grad_norm=1.0,
            ),
        )
        log_dir = Path(__file__).parent / "logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=str(log_dir), device=cfg.sim.device)
        if args.checkpoint:
            runner.load(str(args.checkpoint.resolve()))
        if args.play:
            policy = runner.get_inference_policy(device=cfg.sim.device)
            obs = env.get_observations()
            with torch.inference_mode():
                for _ in range(600):
                    if not app.is_running():
                        break
                    obs, _, _, _ = env.step(policy(obs))
        else:
            runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
            print(f"SO101_TRAINING_OK: {log_dir}")
    finally:
        env.close()


try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
