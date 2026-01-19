import math
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces


class ArenaObstacleAvoidEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        gui: bool = False,
        render_mode: Optional[str] = None,
        arena_half_extent: float = 3.0,
        max_steps: int = 300,
        num_lidar_rays: int = 12,
        lidar_max_distance: float = 3.0,
        robot_radius: float = 0.2,
        goal_distance_threshold: float = 0.3,
        min_start_goal_distance: float = 1.5,
        v_max: float = 0.8,
        w_max: float = 1.5,
    ) -> None:
        super().__init__()

        self.gui = gui
        self.render_mode = render_mode
        self.arena_half_extent = arena_half_extent
        self.max_steps = max_steps
        self.num_lidar_rays = num_lidar_rays
        self.lidar_max_distance = lidar_max_distance
        self.robot_radius = robot_radius
        self.goal_distance_threshold = goal_distance_threshold
        self.min_start_goal_distance = min_start_goal_distance
        self.v_max = v_max
        self.w_max = w_max

        self.connection_mode = p.GUI if self.gui else p.DIRECT
        self.client_id = p.connect(self.connection_mode)

        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(1.0 / self.metadata["render_fps"], physicsClientId=self.client_id)

        self.plane_id: Optional[int] = None
        self.wall_ids: list[int] = []
        self.obstacle_ids: list[int] = []
        self.robot_id: Optional[int] = None
        self.goal_id: Optional[int] = None

        self.step_count: int = 0
        self.goal_position: np.ndarray = np.zeros(3, dtype=np.float32)
        self.prev_goal_distance: float = 0.0
        self.current_v: float = 0.0
        self.current_w: float = 0.0

        self.min_obstacles = 5
        self.max_obstacles = 12

        low_obs = np.array(
            [0.0, -math.pi, 0.0, -self.w_max] + [0.0] * self.num_lidar_rays,
            dtype=np.float32,
        )
        high_obs = np.array(
            [
                self.arena_half_extent * 2.0,
                math.pi,
                self.v_max,
                self.w_max,
            ]
            + [self.lidar_max_distance] * self.num_lidar_rays,
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low=low_obs, high=high_obs, dtype=np.float32)

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _reset_simulation(self) -> None:
        p.resetSimulation(physicsClientId=self.client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(1.0 / self.metadata["render_fps"], physicsClientId=self.client_id)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)

    def _create_plane_and_walls(self) -> None:
        self.plane_id = p.loadURDF("plane.urdf", physicsClientId=self.client_id)

        wall_thickness = 0.1
        wall_height = 0.5

        half = self.arena_half_extent

        wall_collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[half, wall_thickness / 2.0, wall_height / 2.0],
            physicsClientId=self.client_id,
        )
        wall_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[half, wall_thickness / 2.0, wall_height / 2.0],
            rgbaColor=[0.7, 0.7, 0.7, 1.0],
            physicsClientId=self.client_id,
        )

        north = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=wall_collision,
            baseVisualShapeIndex=wall_visual,
            basePosition=[0.0, half, wall_height / 2.0],
            physicsClientId=self.client_id,
        )
        south = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=wall_collision,
            baseVisualShapeIndex=wall_visual,
            basePosition=[0.0, -half, wall_height / 2.0],
            physicsClientId=self.client_id,
        )

        wall_collision_side = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[wall_thickness / 2.0, half, wall_height / 2.0],
            physicsClientId=self.client_id,
        )
        wall_visual_side = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[wall_thickness / 2.0, half, wall_height / 2.0],
            rgbaColor=[0.7, 0.7, 0.7, 1.0],
            physicsClientId=self.client_id,
        )

        east = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=wall_collision_side,
            baseVisualShapeIndex=wall_visual_side,
            basePosition=[half, 0.0, wall_height / 2.0],
            physicsClientId=self.client_id,
        )
        west = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=wall_collision_side,
            baseVisualShapeIndex=wall_visual_side,
            basePosition=[-half, 0.0, wall_height / 2.0],
            physicsClientId=self.client_id,
        )

        self.wall_ids = [north, south, east, west]

    def _sample_position(self, margin: float) -> np.ndarray:
        x = self.np_random.uniform(-self.arena_half_extent + margin, self.arena_half_extent - margin)
        y = self.np_random.uniform(-self.arena_half_extent + margin, self.arena_half_extent - margin)
        return np.array([x, y, 0.0], dtype=np.float32)

    def _spawn_robot_and_goal(self) -> Tuple[np.ndarray, np.ndarray]:
        margin = self.robot_radius + 0.3

        while True:
            robot_pos = self._sample_position(margin)
            goal_pos = self._sample_position(margin)
            dist = np.linalg.norm(robot_pos[:2] - goal_pos[:2])
            if dist >= self.min_start_goal_distance:
                break

        robot_collision = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=self.robot_radius,
            height=0.2,
            physicsClientId=self.client_id,
        )
        robot_visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=self.robot_radius,
            length=0.2,
            rgbaColor=[0.1, 0.4, 0.8, 1.0],
            physicsClientId=self.client_id,
        )

        yaw = self.np_random.uniform(-math.pi, math.pi)
        orn = p.getQuaternionFromEuler([0.0, 0.0, yaw])

        self.robot_id = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=robot_collision,
            baseVisualShapeIndex=robot_visual,
            basePosition=[float(robot_pos[0]), float(robot_pos[1]), 0.1],
            baseOrientation=orn,
            physicsClientId=self.client_id,
        )

        goal_visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.15,
            rgbaColor=[0.1, 0.9, 0.1, 1.0],
            physicsClientId=self.client_id,
        )
        self.goal_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=goal_visual,
            basePosition=[float(goal_pos[0]), float(goal_pos[1]), 0.15],
            physicsClientId=self.client_id,
        )

        return robot_pos, goal_pos

    def _spawn_obstacles(self, robot_pos: np.ndarray, goal_pos: np.ndarray) -> None:
        self.obstacle_ids = []
        min_clearance = self.robot_radius + 0.4
        margin = self.robot_radius + 0.3

        num_obstacles = int(self.np_random.integers(self.min_obstacles, self.max_obstacles + 1))

        collision_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[0.15, 0.15, 0.25],
            physicsClientId=self.client_id,
        )
        visual_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.15, 0.15, 0.25],
            rgbaColor=[0.8, 0.3, 0.3, 1.0],
            physicsClientId=self.client_id,
        )

        placed_positions: list[np.ndarray] = []

        for _ in range(num_obstacles):
            for _ in range(50):
                pos = self._sample_position(margin)
                valid = True
                if np.linalg.norm(pos[:2] - robot_pos[:2]) < min_clearance:
                    valid = False
                if np.linalg.norm(pos[:2] - goal_pos[:2]) < min_clearance:
                    valid = False
                for other in placed_positions:
                    if np.linalg.norm(pos[:2] - other[:2]) < min_clearance:
                        valid = False
                        break
                if valid:
                    body_id = p.createMultiBody(
                        baseMass=0.0,
                        baseCollisionShapeIndex=collision_shape,
                        baseVisualShapeIndex=visual_shape,
                        basePosition=[float(pos[0]), float(pos[1]), 0.25],
                        physicsClientId=self.client_id,
                    )
                    self.obstacle_ids.append(body_id)
                    placed_positions.append(pos)
                    break

    def _get_robot_pose(self) -> Tuple[np.ndarray, float]:
        assert self.robot_id is not None
        pos, orn = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client_id)
        euler = p.getEulerFromQuaternion(orn)
        yaw = float(euler[2])
        return np.array(pos, dtype=np.float32), yaw

    def _compute_goal_distance_and_angle(self) -> Tuple[float, float]:
        robot_pos, yaw = self._get_robot_pose()
        vec = self.goal_position[:2] - robot_pos[:2]
        dist = float(np.linalg.norm(vec))
        angle_to_goal = math.atan2(float(vec[1]), float(vec[0]))
        goal_angle = self._wrap_angle(angle_to_goal - yaw)
        return dist, goal_angle

    def _wrap_angle(self, angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def _compute_lidar(self) -> np.ndarray:
        robot_pos, yaw = self._get_robot_pose()
        origin = np.array(robot_pos)
        origin[2] = 0.1

        angles = []
        for i in range(self.num_lidar_rays):
            a = -math.pi + 2.0 * math.pi * i / self.num_lidar_rays
            angles.append(a)

        ray_from = []
        ray_to = []
        for a in angles:
            direction_yaw = yaw + a
            dx = self.lidar_max_distance * math.cos(direction_yaw)
            dy = self.lidar_max_distance * math.sin(direction_yaw)
            start = [float(origin[0]), float(origin[1]), float(origin[2])]
            end = [float(origin[0] + dx), float(origin[1] + dy), float(origin[2])]
            ray_from.append(start)
            ray_to.append(end)

        results = p.rayTestBatch(ray_from, ray_to, physicsClientId=self.client_id)
        distances = []
        for hit, from_pos, to_pos, hit_fraction in zip(
            [r[0] for r in results],
            ray_from,
            ray_to,
            [r[2] for r in results],
        ):
            if hit == -1:
                distances.append(self.lidar_max_distance)
            else:
                distances.append(float(hit_fraction) * self.lidar_max_distance)

        return np.array(distances, dtype=np.float32)

    def _get_observation(self) -> np.ndarray:
        dist, goal_angle = self._compute_goal_distance_and_angle()
        lidar = self._compute_lidar()
        obs = np.concatenate(
            [
                np.array(
                    [dist, goal_angle, self.current_v, self.current_w],
                    dtype=np.float32,
                ),
                lidar,
            ]
        )
        return obs.astype(np.float32)

    def _check_collision(self) -> bool:
        assert self.robot_id is not None
        contact_points = p.getContactPoints(bodyA=self.robot_id, physicsClientId=self.client_id)
        if not contact_points:
            return False
        for cp in contact_points:
            other_id = cp[2] if cp[1] == self.robot_id else cp[1]
            if self.plane_id is not None and other_id == self.plane_id:
                continue
            return True
        return False

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        self._reset_simulation()
        self.step_count = 0
        self.current_v = 0.0
        self.current_w = 0.0

        self._create_plane_and_walls()
        dist = 0.0

        for _ in range(20):
            robot_pos, goal_pos = self._spawn_robot_and_goal()
            self.goal_position = goal_pos
            self._spawn_obstacles(robot_pos, goal_pos)
            dist, _ = self._compute_goal_distance_and_angle()
            collided = self._check_collision()
            min_goal_dist = max(self.goal_distance_threshold + 0.2, self.min_start_goal_distance - 0.1)
            if not collided and dist >= min_goal_dist:
                break

        self.prev_goal_distance = dist

        obs = self._get_observation()
        info: Dict[str, Any] = {"is_success": False}

        if self.render_mode == "human" and self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1, physicsClientId=self.client_id)

        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1

        action = np.clip(action, self.action_space.low, self.action_space.high)
        v_norm = float(action[0])
        w_norm = float(action[1])

        self.current_v = (v_norm + 1.0) * 0.5 * self.v_max
        self.current_w = w_norm * self.w_max

        robot_pos, yaw = self._get_robot_pose()

        dt = 1.0 / self.metadata["render_fps"]
        dx = self.current_v * math.cos(yaw) * dt
        dy = self.current_v * math.sin(yaw) * dt
        new_x = float(robot_pos[0] + dx)
        new_y = float(robot_pos[1] + dy)
        new_yaw = self._wrap_angle(yaw + self.current_w * dt)

        new_pos = [new_x, new_y, float(robot_pos[2])]
        new_orn = p.getQuaternionFromEuler([0.0, 0.0, new_yaw])

        assert self.robot_id is not None
        p.resetBasePositionAndOrientation(
            self.robot_id,
            new_pos,
            new_orn,
            physicsClientId=self.client_id,
        )
        p.stepSimulation(physicsClientId=self.client_id)

        dist, _ = self._compute_goal_distance_and_angle()
        delta_distance = self.prev_goal_distance - dist

        reward = 0.0
        reward += delta_distance
        reward -= 0.01
        reward -= 0.001 * abs(self.current_w)

        collided = self._check_collision()
        reached_goal = dist < self.goal_distance_threshold

        terminated = False
        truncated = False

        if collided:
            reward -= 50.0
            terminated = True
        elif reached_goal:
            reward += 100.0
            terminated = True

        if self.step_count >= self.max_steps and not terminated:
            truncated = True

        self.prev_goal_distance = dist

        obs = self._get_observation()
        is_success = bool(terminated and reached_goal and not collided)
        info: Dict[str, Any] = {"is_success": is_success}

        if self.render_mode == "human" and self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING, 1, physicsClientId=self.client_id)

        return obs, float(reward), terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "rgb_array":
            width = 640
            height = 480
            view_matrix = p.computeViewMatrix(
                cameraEyePosition=[0.0, -self.arena_half_extent * 2.0, 3.0],
                cameraTargetPosition=[0.0, 0.0, 0.0],
                cameraUpVector=[0.0, 0.0, 1.0],
                physicsClientId=self.client_id,
            )
            proj_matrix = p.computeProjectionMatrixFOV(
                fov=60.0,
                aspect=float(width) / float(height),
                nearVal=0.1,
                farVal=20.0,
            )
            _, _, px, _, _ = p.getCameraImage(
                width,
                height,
                viewMatrix=view_matrix,
                projectionMatrix=proj_matrix,
                renderer=p.ER_TINY_RENDERER,
                physicsClientId=self.client_id,
            )
            rgb_array = np.array(px, dtype=np.uint8).reshape(height, width, 4)[..., :3]
            return rgb_array
        return None

    def close(self) -> None:
        if p.isConnected(self.client_id):
            p.disconnect(self.client_id)



