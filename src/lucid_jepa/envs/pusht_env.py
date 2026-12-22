"""Push-T environment wrapper matching ``swm/PushT-v1`` and ``quentinll/lewm-pusht``."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Literal

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pymunk
from PIL import Image
from pymunk.space_debug_draw_options import SpaceDebugColor
from pymunk.vec2d import Vec2d

from lucid_jepa.envs.base import BaseEnv, EnvStepOutput

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

_BG_COLOR = np.array([255, 255, 255], dtype=np.uint8)
_WALL_COLOR = pygame.Color("LightGray")
_AGENT_COLOR = pygame.Color("RoyalBlue")
_BLOCK_COLOR = pygame.Color("LightSlateGray")
_GOAL_COLOR = pygame.Color("LightGreen")


def _light_color(color: SpaceDebugColor) -> SpaceDebugColor:
    rgb = np.minimum(1.2 * np.float32([color.r, color.g, color.b, color.a]), np.float32([255]))
    return SpaceDebugColor(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(rgb[3]))


def _to_pygame(p: tuple[float, float]) -> tuple[int, int]:
    # swm/PushT-v1 uses positive_y_is_up = False
    return round(p[0]), round(p[1])


class _DrawOptions(pymunk.SpaceDebugDrawOptions):
    """Exact replica of ``stable_worldmodel.envs.utils.DrawOptions``."""

    def __init__(self, surface: pygame.Surface) -> None:
        self.surface = surface
        super().__init__()

    def draw_circle(
        self,
        pos: Vec2d,
        angle: float,
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        del angle, outline_color
        p = _to_pygame(pos)
        pygame.draw.circle(self.surface, fill_color.as_int(), p, round(radius), 0)
        pygame.draw.circle(self.surface, _light_color(fill_color).as_int(), p, round(radius - 4), 0)

    def draw_segment(self, a: Vec2d, b: Vec2d, color: SpaceDebugColor) -> None:
        pygame.draw.aalines(self.surface, color.as_int(), False, [_to_pygame(a), _to_pygame(b)])

    def draw_fat_segment(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        del outline_color
        p1 = _to_pygame(a)
        p2 = _to_pygame(b)
        r = round(max(1, radius * 2))
        pygame.draw.lines(self.surface, fill_color.as_int(), False, [p1, p2], r)
        if r > 2:
            orthog = [abs(p2[1] - p1[1]), abs(p2[0] - p1[0])]
            if orthog[0] == 0 and orthog[1] == 0:
                return
            scale = radius / (orthog[0] * orthog[0] + orthog[1] * orthog[1]) ** 0.5
            ox = round(orthog[0] * scale)
            oy = round(orthog[1] * scale)
            points = [
                (p1[0] - ox, p1[1] - oy),
                (p1[0] + ox, p1[1] + oy),
                (p2[0] + ox, p2[1] + oy),
                (p2[0] - ox, p2[1] - oy),
            ]
            pygame.draw.polygon(self.surface, fill_color.as_int(), points)
            pygame.draw.circle(
                self.surface, fill_color.as_int(), (round(p1[0]), round(p1[1])), round(radius)
            )
            pygame.draw.circle(
                self.surface, fill_color.as_int(), (round(p2[0]), round(p2[1])), round(radius)
            )

    def draw_polygon(
        self,
        verts: Sequence[tuple[float, float]],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        del radius, outline_color
        ps = [_to_pygame(v) for v in verts]
        ps.append(ps[0])
        pygame.draw.polygon(self.surface, _light_color(fill_color).as_int(), ps)
        border_r = 2
        for i in range(len(verts)):
            self.draw_fat_segment(
                verts[i], verts[(i + 1) % len(verts)], border_r, fill_color, fill_color
            )

    def draw_dot(self, size: float, pos: tuple[float, float], color: SpaceDebugColor) -> None:
        pygame.draw.circle(self.surface, color.as_int(), _to_pygame(pos), round(size), 0)


class PushTEnv(BaseEnv):
    """Action-blocked Push-T environment with exact GT instance segmentation masks.

    Classes in ``gt_instance_mask``:
        0: static background (including walls and green target outline)
        1: controllable agent pusher disk
        2: interactable T-shaped rigid block
    """

    def __init__(
        self,
        img_size: int = 224,
        mask_size: int = 64,
        action_block: int = 5,
        max_steps: int = 10,
        goal_mode: Literal["reachable", "fixed"] = "reachable",
        goal_offset_steps: int = 25,
        normalize_imagenet: bool = True,
        with_target: bool = True,
        action_mean: tuple[float, float] = (0.0, 0.0),
        action_std: tuple[float, float] = (0.5, 0.5),
        action_scaler_path: str | None = None,
        success_pos_threshold: float = 20.0,
        success_angle_threshold: float = float(np.pi / 9.0),
        block_mass_scale: float = 1.0,
        block_friction_scale: float = 1.0,
        action_gain_scale: float = 1.0,
        brightness_scale: float = 1.0,
        color_tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
        bg_color: tuple[int, int, int] | None = None,
        num_distractors: int = 0,
    ) -> None:
        if action_block < 1:
            raise ValueError(f"action_block must be >= 1, got {action_block}.")
        if goal_mode not in ("reachable", "fixed"):
            raise ValueError(f"goal_mode must be 'reachable' or 'fixed', got {goal_mode!r}.")

        self._img_size = int(img_size)
        self._mask_size = int(mask_size)
        self.action_block = int(action_block)
        self.max_steps = int(max_steps)
        self.goal_mode = goal_mode
        self.goal_offset_steps = int(goal_offset_steps)
        self.normalize_imagenet = bool(normalize_imagenet)
        self.with_target = bool(with_target)
        self.block_mass_scale = float(block_mass_scale)
        self.block_friction_scale = float(block_friction_scale)
        self.action_gain_scale = float(action_gain_scale)
        self.brightness_scale = float(brightness_scale)
        self.color_tint = tuple(float(c) for c in color_tint)
        self.bg_color = tuple(int(c) for c in bg_color) if bg_color is not None else None
        self.num_distractors = max(0, int(num_distractors))
        self._distractor_rng = np.random.default_rng(1337)
        self._distractors: list[tuple[int, int, int, tuple[int, int, int]]] = []
        if action_scaler_path is not None:
            from lucid_jepa.envs.action_scaler import ActionScaler

            scaler = ActionScaler.from_json(action_scaler_path)
            if scaler.dim != 2:
                raise ValueError(
                    f"PushTEnv expects 2D sub-action scaler, got dim={scaler.dim} "
                    f"from {action_scaler_path}."
                )
            self.action_mean = scaler.mean.copy()
            self.action_std = scaler.std.copy()
            self.action_scaler_path: str | None = str(action_scaler_path)
        else:
            self.action_mean = np.asarray(action_mean, dtype=np.float32).reshape(2)
            self.action_std = np.asarray(action_std, dtype=np.float32).reshape(2)
            self.action_scaler_path = None
        self.success_pos_threshold = float(success_pos_threshold)
        self.success_angle_threshold = float(success_angle_threshold)

        # Exact swm/PushT-v1 physics constants
        self.window_size = 512
        self.control_hz = 10
        self.dt = 0.01
        self.k_p = 100.0
        self.k_v = 20.0
        self.action_scale = 100.0
        self.agent_scale = 40.0
        self.block_scale = 30.0
        self.goal_pose = np.array([256.0, 256.0, np.pi / 4.0], dtype=np.float64)

        self._rng = np.random.default_rng(0)
        self._space: pymunk.Space | None = None
        self._agent: pymunk.Body | None = None
        self._block: pymunk.Body | None = None
        self._n_contact_points = 0
        self._step_count = 0
        self._goal_state = np.zeros(7, dtype=np.float64)
        self._goal_obs = np.zeros((3, self._img_size, self._img_size), dtype=np.float32)
        self._goal_mask = np.zeros((self._mask_size, self._mask_size), dtype=np.int64)

    @property
    def action_dim(self) -> int:
        return 2 * self.action_block

    @property
    def proprio_dim(self) -> int:
        return 4

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        return (3, self._img_size, self._img_size)

    @property
    def mask_shape(self) -> tuple[int, int]:
        return (self._mask_size, self._mask_size)

    @property
    def num_mask_classes(self) -> int:
        return 3

    def _setup_space(self) -> None:
        space = pymunk.Space()
        space.gravity = (0.0, 0.0)
        space.damping = 0.0

        wall_coords = [
            ((5, 506), (5, 5)),
            ((5, 5), (506, 5)),
            ((506, 5), (506, 506)),
            ((5, 506), (506, 506)),
        ]
        walls = []
        for a, b in wall_coords:
            seg = pymunk.Segment(space.static_body, a, b, 2.0)
            seg.color = _WALL_COLOR
            walls.append(seg)
        space.add(*walls)

        # Agent kinematic circle (scale=40 -> radius=15.0)
        agent_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        agent_body.position = (256.0, 400.0)
        agent_body.friction = 1.0
        agent_shape = pymunk.Circle(agent_body, 0.375 * self.agent_scale)
        agent_shape.color = _AGENT_COLOR
        space.add(agent_body, agent_shape)

        # T-block rigid body matching swm/PushT-v1 add_tee(scale=30, length=4)
        mass = 1.0 * self.block_mass_scale
        s = self.block_scale
        length = 4.0
        verts1 = [
            (-length * s / 2, s),
            (length * s / 2, s),
            (length * s / 2, 0.0),
            (-length * s / 2, 0.0),
        ]
        verts2 = [
            (-s / 2, s),
            (-s / 2, length * s),
            (s / 2, length * s),
            (s / 2, s),
        ]
        inertia = pymunk.moment_for_poly(mass, vertices=verts1) + pymunk.moment_for_poly(
            mass, vertices=verts1
        )
        block_body = pymunk.Body(mass, inertia)
        shape1 = pymunk.Poly(block_body, verts1)
        shape2 = pymunk.Poly(block_body, verts2)
        shape1.color = _BLOCK_COLOR
        shape2.color = _BLOCK_COLOR
        if self.block_friction_scale != 1.0:
            fric = float(self.block_friction_scale)
            shape1.friction = fric
            shape2.friction = fric
            agent_shape.friction = fric
        block_body.center_of_gravity = (shape1.center_of_gravity + shape2.center_of_gravity) / 2.0
        block_body.position = (400.0, 100.0)
        block_body.angle = 0.0
        block_body.friction = 1.0
        space.add(block_body, shape1, shape2)

        def _on_post_solve(arbiter, _space, _data) -> None:
            self._n_contact_points += len(arbiter.contact_point_set.points)

        # Compatible with both pymunk 7+ (on_collision) and pymunk 6 (add_collision_handler)
        if hasattr(space, "on_collision"):
            space.on_collision(0, 0, post_solve=_on_post_solve)
        else:
            handler = space.add_collision_handler(0, 0)
            handler.post_solve = _on_post_solve

        self._space = space
        self._agent = agent_body
        self._block = block_body
        self._n_contact_points = 0

    def _set_state(self, state: Sequence[float] | np.ndarray) -> None:
        assert self._space is not None and self._agent is not None and self._block is not None
        vals = [float(x) for x in state]
        self._agent.velocity = (vals[5], vals[6]) if len(vals) >= 7 else (0.0, 0.0)
        self._agent.position = (vals[0], vals[1])
        self._block.angle = vals[4]
        self._block.position = (vals[2], vals[3])
        self._block.velocity = (0.0, 0.0)
        self._block.angular_velocity = 0.0
        self._space.step(self.dt)

    def _get_state(self) -> np.ndarray:
        assert self._agent is not None and self._block is not None
        return np.array(
            [
                self._agent.position.x,
                self._agent.position.y,
                self._block.position.x,
                self._block.position.y,
                self._block.angle % (2.0 * np.pi),
                self._agent.velocity.x,
                self._agent.velocity.y,
            ],
            dtype=np.float64,
        )

    def _get_proprio(self, state: np.ndarray) -> np.ndarray:
        return np.concatenate([state[:2], state[-2:]]).astype(np.float32)

    def _sample_distractors(self, seed_offset: int = 0) -> None:
        if self.num_distractors <= 0:
            self._distractors = []
            return
        rng = np.random.default_rng(1337 + int(seed_offset))
        items: list[tuple[int, int, int, tuple[int, int, int]]] = []
        for _ in range(self.num_distractors):
            cx = int(rng.integers(30, self.window_size - 30))
            cy = int(rng.integers(30, self.window_size - 30))
            rad = int(rng.integers(14, 34))
            rgb = (
                int(rng.integers(90, 235)),
                int(rng.integers(90, 235)),
                int(rng.integers(90, 235)),
            )
            items.append((cx, cy, rad, rgb))
        self._distractors = items

    def _render_rgb(self) -> np.ndarray:
        assert self._space is not None and self._block is not None
        canvas = pygame.Surface((self.window_size, self.window_size))
        bg = list(self.bg_color) if self.bg_color is not None else _BG_COLOR.tolist()
        canvas.fill(bg)
        for cx, cy, rad, rgb in self._distractors:
            pygame.draw.circle(canvas, rgb, (cx, cy), rad, 0)
        draw_options = _DrawOptions(canvas)

        if self.with_target:
            goal_body = pymunk.Body(1.0, pymunk.moment_for_box(1.0, (50.0, 100.0)))
            goal_body.position = (float(self.goal_pose[0]), float(self.goal_pose[1]))
            goal_body.angle = float(self.goal_pose[2])
            for shape in self._block.shapes:
                pts = [_to_pygame(goal_body.local_to_world(v)) for v in shape.get_vertices()]
                pts.append(pts[0])
                pygame.draw.polygon(canvas, _GOAL_COLOR, pts)

        self._space.debug_draw(draw_options)
        raw = np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))
        if raw.shape[0] != self._img_size or raw.shape[1] != self._img_size:
            pil = Image.fromarray(raw).resize(
                (self._img_size, self._img_size), resample=Image.Resampling.BILINEAR
            )
            raw = np.asarray(pil, dtype=np.uint8)

        img = np.transpose(raw.astype(np.float32) / 255.0, axes=(2, 0, 1))
        if self.brightness_scale != 1.0 or self.color_tint != (1.0, 1.0, 1.0):
            tint = np.array(self.color_tint, dtype=np.float32).reshape(3, 1, 1)
            img = np.clip(img * self.brightness_scale * tint, 0.0, 1.0)
        if self.normalize_imagenet:
            img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
        return np.ascontiguousarray(img, dtype=np.float32)

    def _render_mask(self) -> np.ndarray:
        assert self._agent is not None and self._block is not None
        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((0, 0, 0))

        # Class 2: T-block rigid body
        for shape in self._block.shapes:
            pts = [_to_pygame(self._block.local_to_world(v)) for v in shape.get_vertices()]
            pygame.draw.polygon(canvas, (2, 2, 2), pts)

        # Class 1: Agent pusher circle (drawn on top matching RGB occlusion order)
        for shape in self._agent.shapes:
            if isinstance(shape, pymunk.Circle):
                center = _to_pygame(self._agent.local_to_world(shape.offset))
                pygame.draw.circle(canvas, (1, 1, 1), center, round(shape.radius), 0)

        # Extract channel 0 (shape: H, W)
        mask_full = np.transpose(np.array(pygame.surfarray.pixels3d(canvas))[:, :, 0], axes=(1, 0))
        if mask_full.shape[0] != self._mask_size or mask_full.shape[1] != self._mask_size:
            pil = Image.fromarray(mask_full.astype(np.uint8)).resize(
                (self._mask_size, self._mask_size), resample=Image.Resampling.NEAREST
            )
            mask_full = np.asarray(pil, dtype=np.uint8)
        return np.ascontiguousarray(mask_full, dtype=np.int64)

    def _step_raw_subaction(self, raw_action: np.ndarray) -> None:
        assert self._space is not None and self._agent is not None
        act = np.clip(np.asarray(raw_action, dtype=np.float64).reshape(2), -1.0, 1.0)
        target = np.array(self._agent.position, dtype=np.float64) + act * (
            self.action_scale * self.action_gain_scale
        )
        n_substeps = int(1.0 / (self.dt * self.control_hz))
        for _ in range(n_substeps):
            acc = self.k_p * (Vec2d(*target) - self._agent.position) + self.k_v * (
                Vec2d(0.0, 0.0) - self._agent.velocity
            )
            self._agent.velocity += acc * self.dt
            self._space.step(self.dt)

    def _sample_raw_interaction_subaction(
        self,
        rng: np.random.Generator,
        dist_constraint: float = 100.0,
    ) -> np.ndarray:
        """Sample a 2D raw Push-T sub-action near the T-block (matches WeakPolicy)."""
        assert self._agent is not None and self._block is not None
        agent_pos = np.array(self._agent.position, dtype=np.float64)
        block_pos = np.array(self._block.position, dtype=np.float64)
        delta = rng.uniform(-1.0, 1.0, size=2) * self.action_scale
        target = np.clip(
            agent_pos + delta, block_pos - dist_constraint, block_pos + dist_constraint
        )
        raw = (target - agent_pos) / self.action_scale
        return np.clip(raw, -1.0, 1.0).astype(np.float32)

    def sample_interaction_action(
        self,
        rng: np.random.Generator,
        dist_constraint: float = 100.0,
    ) -> np.ndarray:
        """Sample a normalized action-block vector biased toward contacting the T-block."""
        assert self._space is not None and self._agent is not None and self._block is not None
        # Roll forward temporarily on a saved state to generate coherent sub-actions
        saved = self._get_state()
        raw_subactions: list[np.ndarray] = []
        for _ in range(self.action_block):
            raw = self._sample_raw_interaction_subaction(rng, dist_constraint=dist_constraint)
            raw_subactions.append(raw)
            self._step_raw_subaction(raw)
        self._set_state(saved)
        normed = [(raw - self.action_mean) / self.action_std for raw in raw_subactions]
        return np.concatenate(normed, axis=0).astype(np.float32)

    def _eval_state(self, cur_state: np.ndarray) -> tuple[bool, float, float, float, float]:
        pos_diff = float(np.linalg.norm(self._goal_state[:4] - cur_state[:4]))
        agent_err = float(np.linalg.norm(self._goal_state[:2] - cur_state[:2]))
        block_err = float(np.linalg.norm(self._goal_state[2:4] - cur_state[2:4]))
        angle_diff = abs(float(self._goal_state[4] - cur_state[4])) % (2.0 * np.pi)
        angle_diff = min(angle_diff, 2.0 * np.pi - angle_diff)
        success = (
            pos_diff < self.success_pos_threshold and angle_diff < self.success_angle_threshold
        )
        state_dist = float(np.linalg.norm(self._goal_state - cur_state))
        return success, state_dist, agent_err, block_err, angle_diff

    def _build_info(self, state: np.ndarray, done: bool) -> dict[str, object]:
        success, state_dist, agent_err, block_err, angle_diff = self._eval_state(state)
        n_substeps = int(1.0 / (self.dt * self.control_hz))
        n_contacts = int(np.ceil(self._n_contact_points / max(1, n_substeps * self.action_block)))
        return {
            "reward": -state_dist,
            "done": done,
            "success": success,
            "object_to_goal_dist": block_err,
            "agent_pos_err": agent_err,
            "block_pos_err": block_err,
            "block_angle_err": angle_diff,
            "state_dist": state_dist,
            "n_contacts": n_contacts,
            "step": self._step_count,
        }

    def reset(self, seed: int | None = None) -> EnvStepOutput:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._setup_space()
        self._sample_distractors(seed_offset=int(seed) if seed is not None else 0)

        # Sample non-overlapping initial state within swm/PushT-v1 variation bounds
        for _ in range(20):
            agent_start = self._rng.uniform(50.0, 450.0, size=2)
            block_start = self._rng.uniform(100.0, 400.0, size=2)
            if np.linalg.norm(agent_start - block_start) >= 70.0:
                break
        block_angle = float(self._rng.uniform(-np.pi, np.pi))
        init_state = np.array(
            [agent_start[0], agent_start[1], block_start[0], block_start[1], block_angle, 0.0, 0.0],
            dtype=np.float64,
        )
        self._set_state(init_state)

        if self.goal_mode == "fixed":
            goal_agent = np.array([256.0, 400.0], dtype=np.float64)
            goal_state = np.array(
                [
                    goal_agent[0],
                    goal_agent[1],
                    self.goal_pose[0],
                    self.goal_pose[1],
                    self.goal_pose[2],
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )
            self._set_state(goal_state)
        else:
            # Generate a reachable goal by stepping goal_offset_steps with interaction policy
            best_goal_state = init_state.copy()
            best_block_move = -1.0
            for _ in range(5):
                self._set_state(init_state)
                for _ in range(self.goal_offset_steps):
                    raw = self._sample_raw_interaction_subaction(self._rng, dist_constraint=90.0)
                    self._step_raw_subaction(raw)
                cand = self._get_state()
                move = float(np.linalg.norm(cand[2:4] - init_state[2:4]))
                if move > best_block_move:
                    best_block_move = move
                    best_goal_state = cand
                if move >= 15.0:
                    break
            goal_state = best_goal_state
            self._set_state(goal_state)

        self._goal_state = goal_state.copy()
        self._goal_obs = self._render_rgb()
        self._goal_mask = self._render_mask()

        # Restore initial episode state cleanly
        self._set_state(init_state)
        self._n_contact_points = 0
        cur_state = self._get_state()
        obs = self._render_rgb()
        mask = self._render_mask()
        info = self._build_info(cur_state, done=False)
        return EnvStepOutput(obs, self._get_proprio(cur_state), mask, info)

    def reset_from_states(
        self,
        init_state: Sequence[float] | np.ndarray,
        goal_state: Sequence[float] | np.ndarray,
    ) -> EnvStepOutput:
        """Reset deterministically from explicit dataset ``(init_state, goal_state)`` vectors."""
        self._step_count = 0
        self._setup_space()

        goal_arr = np.asarray(goal_state, dtype=np.float64).reshape(-1)
        init_arr = np.asarray(init_state, dtype=np.float64).reshape(-1)
        self._sample_distractors(seed_offset=int(round(float(init_arr[0]) + float(init_arr[1]))))
        self._set_state(goal_arr)
        self._goal_state = self._get_state().copy()
        self._goal_obs = self._render_rgb()
        self._goal_mask = self._render_mask()

        self._set_state(init_arr)
        self._n_contact_points = 0
        cur_state = self._get_state()
        obs = self._render_rgb()
        mask = self._render_mask()
        info = self._build_info(cur_state, done=False)
        return EnvStepOutput(obs, self._get_proprio(cur_state), mask, info)

    def step(self, action: np.ndarray) -> EnvStepOutput:
        act = np.asarray(action, dtype=np.float32).reshape(self.action_block, 2)
        self._n_contact_points = 0
        for sub_idx in range(self.action_block):
            raw = act[sub_idx] * self.action_std + self.action_mean
            self._step_raw_subaction(raw)

        self._step_count += 1
        cur_state = self._get_state()
        obs = self._render_rgb()
        mask = self._render_mask()
        success, *_ = self._eval_state(cur_state)
        done = success or (self._step_count >= self.max_steps)
        info = self._build_info(cur_state, done=done)
        return EnvStepOutput(obs, self._get_proprio(cur_state), mask, info)

    def get_goal_observation(self) -> tuple[np.ndarray, np.ndarray]:
        return self._goal_obs.copy(), self._goal_mask.copy()
