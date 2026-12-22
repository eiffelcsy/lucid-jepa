"""Train a Regime A (v1 or v2 multi-step anchored) offline preference adapter.

In v2 mode (``pref_train.manifest_dir=...``), extracts expert positive
trajectories ``tau+`` and physics-anchor ``H=5`` sequences from disjoint
``train_episodes.npz`` / ``val_episodes.npz`` manifests, simulates paired
perturbed suboptimal ``tau-`` rollouts from identical initial states, caches
encoded latents to ``pref_train.pairs_cache_path`` so beta sweeps share one
dataset, and uses early stopping gated by ``val/pred_rollout_mse``.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from lucid_jepa.envs.action_scaler import ActionScaler
from lucid_jepa.factory import build_env, build_scorer, build_world_model
from lucid_jepa.models import JEPAWorldModel
from lucid_jepa.steering import SelectiveWeightAdapter


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _encode_batched(
    world_model: JEPAWorldModel,
    obs: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    orig_shape = obs.shape[:-3]
    flat = obs.reshape(-1, *obs.shape[-3:])
    outs: list[torch.Tensor] = []
    for start in range(0, flat.shape[0], batch_size):
        outs.append(world_model.encode(flat[start : start + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0).reshape(*orig_shape, world_model.latent_dim)


def _reset_manifest_row(env, data, keys: set[str], row_idx: int, goal_row_idx: int):
    """Reset any supported environment to ``row_idx`` with goal at ``goal_row_idx``."""
    env_name = type(env).__name__
    if "OGBenchCube" in env_name and "qpos" in keys and "qvel" in keys:
        bpos_key = (
            "privileged_block_0_pos"
            if "privileged_block_0_pos" in keys
            else ("block_pos" if "block_pos" in keys else None)
        )
        bquat_key = (
            "privileged_block_0_quat"
            if "privileged_block_0_quat" in keys
            else ("block_quat" if "block_quat" in keys else None)
        )
        t_pos = data[bpos_key][goal_row_idx] if bpos_key is not None else None
        t_quat = data[bquat_key][goal_row_idx] if bquat_key is not None else None
        return env.reset_from_states(data["qpos"][row_idx], data["qvel"][row_idx], t_pos, t_quat)

    state_key = "state" if "state" in keys else ("proprio" if "proprio" in keys else None)
    if state_key is None:
        raise ValueError(f"Manifest keys {sorted(keys)} missing state/proprio/qpos.")
    return env.reset_from_states(data[state_key][row_idx], data[state_key][goal_row_idx])


def _collect_manifest_pairs(
    env,
    world_model: JEPAWorldModel,
    npz_path: Path,
    scaler: ActionScaler,
    num_pairs: int,
    horizon: int,
    action_block: int,
    device: torch.device,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Build expert ``tau+``, perturbed ``tau-``, and H-step physics anchors from a manifest."""
    data = np.load(npz_path)
    keys = set(data.files)
    ep_idx = data["episode_idx"].reshape(-1)
    st_idx = data["step_idx"].reshape(-1)
    raw_actions = data["action"]

    rng = np.random.default_rng(seed)
    span = horizon * action_block + 1
    ep_rows: list[tuple[np.ndarray, int]] = []
    for ep in np.unique(ep_idx).tolist():
        rows = np.nonzero(ep_idx == ep)[0]
        rows = rows[np.argsort(st_idx[rows])]
        if len(rows) >= span + 1:
            ep_rows.append((rows, len(rows)))

    init_obs_l, goal_obs_l = [], []
    pos_act_l, neg_act_l = [], []
    anc_obs_seq_l, anc_act_l, anc_nxt_seq_l = [], [], []

    for i in range(num_pairs):
        rows, ep_len = ep_rows[i % len(ep_rows)]
        t0 = int(rng.integers(0, ep_len - span))
        t_goal = min(t0 + 25, ep_len - 1)

        # Render initial + H expert rollout states (for multi-step physics anchor)
        pos_acts = []
        neg_acts = []
        obs_seq = []

        init_out = _reset_manifest_row(env, data, keys, int(rows[t0]), int(rows[t_goal]))
        goal_obs, _ = env.get_goal_observation()
        obs_seq.append(init_out.obs_rgb)

        for k in range(horizon):
            ts = t0 + k * action_block
            blk = raw_actions[rows[ts : ts + action_block]]
            norm_blk = np.concatenate([scaler.normalize(a) for a in blk], axis=0).astype(np.float32)
            pos_acts.append(norm_blk)
            # Perturbed suboptimal negative action block (larger drift away from expert)
            noise = rng.normal(0.0, 1.5, size=norm_blk.shape).astype(np.float32)
            neg_acts.append(np.clip(norm_blk + noise, -4.0, 4.0))

            # Advance simulator along expert action block for physically consistent anchor
            step_out = env.step(norm_blk)
            obs_seq.append(step_out.obs_rgb)

        goal_obs_l.append(goal_obs)
        init_obs_l.append(obs_seq[0])
        pos_act_l.append(np.stack(pos_acts, axis=0))
        neg_act_l.append(np.stack(neg_acts, axis=0))
        anc_obs_seq_l.append(np.stack(obs_seq[:horizon], axis=0))
        anc_nxt_seq_l.append(np.stack(obs_seq[1 : horizon + 1], axis=0))
        anc_act_l.append(np.stack(pos_acts, axis=0))

        if (i + 1) % 100 == 0 or (i + 1) == num_pairs:
            print(f"  collected {i + 1}/{num_pairs} pairs from {npz_path.name}", flush=True)

    # Encode efficiently
    init_obs_t = torch.from_numpy(np.stack(init_obs_l, axis=0))
    goal_obs_t = torch.from_numpy(np.stack(goal_obs_l, axis=0))
    z_0 = _encode_batched(world_model, init_obs_t, device=device, batch_size=64)
    z_goal = _encode_batched(world_model, goal_obs_t, device=device, batch_size=64)

    # Encode anchor sequences [0..H] cleanly once (sharing z_0)
    anc_nxt_t = torch.from_numpy(np.stack(anc_nxt_seq_l, axis=0))
    z_anc_nxt = _encode_batched(world_model, anc_nxt_t, device=device, batch_size=64)
    z_anc_obs = torch.cat([z_0.unsqueeze(1), z_anc_nxt[:, :-1]], dim=1)

    return {
        "z_anchor_obs": z_anc_obs,
        "anchor_actions": torch.from_numpy(np.stack(anc_act_l, axis=0)),
        "z_anchor_next": z_anc_nxt,
        "z_0_pairs": z_0,
        "pos_actions": torch.from_numpy(np.stack(pos_act_l, axis=0)),
        "neg_actions": torch.from_numpy(np.stack(neg_act_l, axis=0)),
        "z_goal_pairs": z_goal,
    }


def _collect_sim_pairs(
    env,
    num_pairs: int,
    candidates_per_pair: int,
    horizon: int,
    history_size: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    init_obs_l, goal_obs_l, pos_acts_l, neg_acts_l = [], [], [], []
    anchor_obs_l, anchor_act_l, anchor_nxt_l = [], [], []

    for ep in range(num_pairs):
        out_init = env.reset(seed=seed + ep)
        goal_obs, _ = env.get_goal_observation()
        saved_state = env._get_state() if hasattr(env, "_get_state") else None
        cand_seqs, cand_dists, cand_obs_seqs = [], [], []

        for _ in range(candidates_per_pair):
            if saved_state is not None:
                env._set_state(saved_state)
            acts, obs_seq = [], [out_init.obs_rgb]
            final_dist = float(
                out_init.info.get("state_dist", out_init.info["object_to_goal_dist"])
            )
            for _ in range(horizon):
                if hasattr(env, "sample_interaction_action"):
                    act = env.sample_interaction_action(rng)
                else:
                    act = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
                step_out = env.step(act)
                acts.append(act)
                obs_seq.append(step_out.obs_rgb)
                final_dist = float(
                    step_out.info.get("state_dist", step_out.info["object_to_goal_dist"])
                )
            cand_seqs.append(np.stack(acts, axis=0))
            cand_dists.append(final_dist)
            cand_obs_seqs.append(obs_seq)

        best_idx = int(np.argmin(cand_dists))
        worst_idx = int(np.argmax(cand_dists))
        init_obs_l.append(out_init.obs_rgb)
        goal_obs_l.append(goal_obs)
        pos_acts_l.append(cand_seqs[best_idx])
        neg_acts_l.append(cand_seqs[worst_idx])

        win_len = min(history_size, horizon)
        anchor_obs_l.append(np.stack(cand_obs_seqs[best_idx][:win_len], axis=0))
        anchor_nxt_l.append(np.stack(cand_obs_seqs[best_idx][1 : 1 + win_len], axis=0))
        anchor_act_l.append(cand_seqs[best_idx][:win_len])

    return (
        torch.from_numpy(np.stack(anchor_obs_l, axis=0)),
        torch.from_numpy(np.stack(anchor_act_l, axis=0)),
        torch.from_numpy(np.stack(anchor_nxt_l, axis=0)),
        torch.from_numpy(np.stack(init_obs_l, axis=0)),
        torch.from_numpy(np.stack(pos_acts_l, axis=0)),
        torch.from_numpy(np.stack(neg_acts_l, axis=0)),
        torch.from_numpy(np.stack(goal_obs_l, axis=0)),
    )


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    device = _resolve_device(str(cfg.device))

    env = build_env(cfg)
    hf_dir = cfg.eval.lewm_hf_dir
    if hf_dir is not None:
        world_model = JEPAWorldModel.from_hf_checkpoint(
            hf_dir,
            sigreg_weight=float(cfg.model.sigreg_weight),
            stop_grad=bool(cfg.model.stop_grad),
            map_location=device,
        ).to(device)
        print(f"Loaded frozen LeWM checkpoint from {hf_dir}")
    else:
        world_model = build_world_model(cfg, action_dim=env.action_dim).to(device)
    world_model.eval()

    scorer = build_scorer(cfg).to(device)
    pt = cfg.pref_train
    manifest_dir = pt.get("manifest_dir", None)
    cache_path = pt.get("pairs_cache_path", None)
    multi_step = bool(pt.get("multi_step_anchor", False))

    val_data: dict[str, torch.Tensor] | None = None
    if cache_path is not None and Path(str(cache_path)).is_file():
        print(f"Loading cached preference pairs from {cache_path} ...")
        payload = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        train_data = {k: v.to(device) for k, v in payload["train"].items()}
        val_data = (
            {k: v.to(device) for k, v in payload["val"].items()}
            if payload.get("val") is not None
            else None
        )
    elif manifest_dir is not None:
        m_dir = Path(str(manifest_dir))
        scaler = ActionScaler.from_json(m_dir / "action_scaler.json")
        n_tr = int(pt.num_pairs)
        n_va = int(pt.get("val_pairs", 100))
        print(f"Collecting {n_tr} train + {n_va} val manifest preference pairs ...")
        tr_cpu = _collect_manifest_pairs(
            env,
            world_model,
            m_dir / "train_episodes.npz",
            scaler,
            n_tr,
            int(pt.horizon),
            int(cfg.env.action_block),
            device,
            int(cfg.seed),
        )
        va_cpu = _collect_manifest_pairs(
            env,
            world_model,
            m_dir / "val_episodes.npz",
            scaler,
            n_va,
            int(pt.horizon),
            int(cfg.env.action_block),
            device,
            int(cfg.seed) + 1000,
        )
        if cache_path is not None:
            cp = Path(str(cache_path))
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"train": tr_cpu, "val": va_cpu}, cp)
            print(f"Cached preference pairs to {cp}")
        train_data = {k: v.to(device) for k, v in tr_cpu.items()}
        val_data = {k: v.to(device) for k, v in va_cpu.items()}
    else:
        print(f"Collecting {pt.num_pairs} simulator preference pairs ...")
        a_obs, a_act, a_nxt, i_obs, p_act, n_act, g_obs = _collect_sim_pairs(
            env=env,
            num_pairs=int(pt.num_pairs),
            candidates_per_pair=int(pt.candidates_per_pair),
            horizon=int(pt.horizon),
            history_size=world_model.history_size,
            seed=int(cfg.seed),
        )
        train_data = {
            "z_anchor_obs": _encode_batched(world_model, a_obs, device).to(device),
            "anchor_actions": a_act.to(device),
            "z_anchor_next": _encode_batched(world_model, a_nxt, device).to(device),
            "z_0_pairs": _encode_batched(world_model, i_obs, device).to(device),
            "pos_actions": p_act.to(device),
            "neg_actions": n_act.to(device),
            "z_goal_pairs": _encode_batched(world_model, g_obs, device).to(device),
        }

    adapter = SelectiveWeightAdapter(
        target_modules=(
            tuple(str(m) for m in cfg.steering.target_modules)
            if cfg.steering.kind == "weight_adapter"
            else ("action_encoder", "adaLN_modulation")
        ),
        rank=int(cfg.steering.rank) if cfg.steering.kind == "weight_adapter" else 4,
        alpha=float(cfg.steering.alpha) if cfg.steering.kind == "weight_adapter" else 1.0,
        lr=float(pt.lr),
        weight_decay=(
            float(cfg.steering.weight_decay) if cfg.steering.kind == "weight_adapter" else 1e-2
        ),
    )
    use_mb = manifest_dir is not None or (cache_path is not None and val_data is not None)
    with adapter:
        adapter.apply(world_model)
        metrics = adapter.preference_update(
            z_anchor_obs=train_data["z_anchor_obs"],
            anchor_actions=train_data["anchor_actions"],
            z_anchor_next=train_data["z_anchor_next"],
            z_0_pairs=train_data["z_0_pairs"],
            pos_actions=train_data["pos_actions"],
            neg_actions=train_data["neg_actions"],
            z_goal_pairs=train_data["z_goal_pairs"],
            scorer=scorer,
            beta=float(pt.beta),
            margin_scale=float(pt.margin_scale),
            num_steps=int(pt.num_steps),
            multi_step_anchor=multi_step,
            batch_size=int(pt.get("batch_size", 32)) if use_mb else None,
            epochs=int(pt.get("epochs", 15)) if use_mb else None,
            val_data=val_data,
            use_adamw=use_mb,
        )
        print(f"[pref beta={pt.beta} multi_step={multi_step}] {metrics}")

        if pt.save_path is not None:
            out_path = Path(str(pt.save_path))
            adapter.save_adapter(
                out_path,
                metadata={
                    "beta": float(pt.beta),
                    "margin_scale": float(pt.margin_scale),
                    "num_pairs": int(train_data["z_0_pairs"].shape[0]),
                    "multi_step_anchor": multi_step,
                    **metrics,
                },
            )
            print(f"Saved Regime A preference adapter to {out_path}")


if __name__ == "__main__":
    main()
