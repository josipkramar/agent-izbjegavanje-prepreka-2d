import os
import time

import numpy as np
from stable_baselines3 import PPO, SAC

from envs import ArenaObstacleAvoidEnv


def load_model(models_dir: str = "models"):
    algo_path = os.path.join(models_dir, "algo.txt")
    algo = None
    if os.path.isfile(algo_path):
        with open(algo_path, "r", encoding="utf-8") as f:
            algo = f.read().strip().lower()

    best_path = os.path.join(models_dir, "best_model.zip")
    latest_path = os.path.join(models_dir, "latest_model.zip")

    def load_with_algo(path: str):
        if algo == "ppo":
            return PPO.load(path)
        if algo == "sac":
            return SAC.load(path)
        try:
            return PPO.load(path)
        except Exception:
            return SAC.load(path)

    if os.path.isfile(best_path):
        return load_with_algo(best_path)

    if os.path.isfile(latest_path):
        return load_with_algo(latest_path)

    raise FileNotFoundError("Nije pronađen trenirani model u direktorijumu models.")


def run_demo(episodes: int = 20) -> None:
    model = load_model()

    env = ArenaObstacleAvoidEnv(gui=True, render_mode="human")

    for ep_idx in range(episodes):
        if ep_idx < episodes // 3:
            mode = "random"
        elif ep_idx < 2 * episodes // 3:
            mode = "noisy"
        else:
            mode = "deterministic"
        print(f"Epizoda {ep_idx + 1}/{episodes}")

        obs, _ = env.reset()
        terminated = False
        truncated = False
        step_idx = 0
        last_info = {}
        last_terminated = False
        last_truncated = False
        while not (terminated or truncated):
            if mode == "random":
                act = env.action_space.sample()
            elif mode == "noisy":
                action, _ = model.predict(obs, deterministic=False)
                if isinstance(action, np.ndarray):
                    base = action
                else:
                    base = np.array(action, dtype=np.float32)
                noise = np.random.normal(0.0, 0.2, size=base.shape)
                act = base + noise
            else:
                action, _ = model.predict(obs, deterministic=True)
                if isinstance(action, np.ndarray):
                    act = action
                else:
                    act = np.array(action, dtype=np.float32)

            act = np.array(act, dtype=np.float32)
            obs, _, terminated, truncated, info = env.step(act)
            time.sleep(1.0 / 30.0)
            last_info = info
            last_terminated = terminated
            last_truncated = truncated
            if step_idx < 5:
                dist_to_goal, _ = env._compute_goal_distance_and_angle()
                collision_flag = env._check_collision()
                print(
                    "step",
                    step_idx,
                    "terminated",
                    terminated,
                    "truncated",
                    truncated,
                    "is_success",
                    info.get("is_success", None),
                    "dist_to_goal",
                    dist_to_goal,
                    "collision",
                    collision_flag,
                )
            step_idx += 1
            if info.get("is_success", False):
                break

        is_success = bool(last_info.get("is_success", False))
        if is_success:
            print("USPJEŠNO – robot je došao do cilja")
        else:
            reason = "nepoznat razlog"
            if last_truncated and not last_terminated:
                reason = "istek vremena (timeout)"
            else:
                collision_flag = env._check_collision()
                if collision_flag:
                    reason = "sudar"
                else:
                    reason = "prekinuta epizoda"
            print("NIJE USPJEŠNO –", reason)

    input("Pritisni Enter za zatvaranje PyBullet prozora...")
    env.close()


if __name__ == "__main__":
    run_demo()

