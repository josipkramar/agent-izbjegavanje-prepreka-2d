import argparse
import os

import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from envs import ArenaObstacleAvoidEnv


class SuccessRateCallback(BaseCallback):
    def __init__(self, eval_freq: int = 10000, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.episode_successes = []

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", None)
        infos = self.locals.get("infos", [])
        if dones is not None:
            for done, info in zip(dones, infos):
                if done:
                    success = bool(info.get("is_success", False))
                    self.episode_successes.append(success)
        if self.eval_freq > 0 and self.num_timesteps % self.eval_freq == 0 and self.episode_successes:
            success_rate = sum(self.episode_successes) / float(len(self.episode_successes))
            if self.verbose > 0:
                print(f"Timesteps: {self.num_timesteps}  Episode success rate: {success_rate:.3f}")
            self.episode_successes.clear()
        return True


def make_env(gui: bool = False) -> gym.Env:
    env = ArenaObstacleAvoidEnv(gui=gui, render_mode="human" if gui else None)
    return env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--total-timesteps", type=int, default=200000)
    parser.add_argument("--eval-freq", type=int, default=20000)
    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--models-dir", type=str, default="models")
    args = parser.parse_args()

    set_random_seed(args.seed)

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.models_dir, exist_ok=True)

    env = DummyVecEnv([lambda: make_env(gui=args.gui)])
    eval_env = DummyVecEnv([lambda: make_env(gui=False)])

    env = VecMonitor(env, args.log_dir)
    eval_env = VecMonitor(eval_env, args.log_dir)

    env.seed(args.seed)
    eval_env.seed(args.seed + 1000)

    tensorboard_log = os.path.join(args.log_dir, args.algo)

    if args.algo == "ppo":
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=tensorboard_log,
        )
    else:
        model = SAC(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=tensorboard_log,
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=args.models_dir,
        log_path=args.log_dir,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        deterministic=False,
        render=False,
    )

    success_callback = SuccessRateCallback(eval_freq=args.eval_freq, verbose=1)

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[eval_callback, success_callback],
    )

    last_model_path = os.path.join(args.models_dir, "latest_model")
    model.save(last_model_path)

    algo_path = os.path.join(args.models_dir, "algo.txt")
    with open(algo_path, "w", encoding="utf-8") as f:
        f.write(args.algo)


if __name__ == "__main__":
    main()
