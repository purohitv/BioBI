"""
biorl_core_v4.py — Confirmatory Study Core Module (Steps 2, 3, 4, 5, 6 Compliant).
Features:
  - Strictly isolated training vs. evaluation RNG streams (explicit torch.Generator + RNG context guard).
  - Locked continuation topology resolver (preventing cross-topology overrides).
  - Full telemetry accounting: joint_interaction_events, initiation_credits, received_interactions,
    in_range_eligible_steps (opportunity), targeted_beams_fired, and untargeted_beams_fired.
  - Full checkpoint metadata (core_sha256, config_sha256, partner assignments, and all RNG states).
"""
import os
import copy
import json
import random
import hashlib
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional

ORIGINAL_DYADS: List[Tuple[int, int]] = [(0, 1), (2, 3), (4, 5), (6, 7)]

REPLACEMENT_MATCHINGS: Dict[str, List[Tuple[int, int]]] = {
    "swap_M1": [(0, 2), (1, 3), (4, 6), (5, 7)],
    "swap_M2": [(0, 4), (1, 5), (2, 6), (3, 7)],
    "swap_M3": [(0, 7), (1, 6), (2, 5), (3, 4)],
}

ALLOWED_CONTINUATION_BRANCHES: Dict[str, Dict[str, Optional[List[Tuple[int, int]]]]] = {
    "persistent_dyads": {
        "sham_original": ORIGINAL_DYADS,
        "swap_M1": REPLACEMENT_MATCHINGS["swap_M1"],
        "swap_M2": REPLACEMENT_MATCHINGS["swap_M2"],
        "swap_M3": REPLACEMENT_MATCHINGS["swap_M3"],
    },
    "reshuffled_dyads": {"continue_reshuffling": None},
    "well_mixed": {"continue_mixing": None},
    "random_suppression": {"continue_suppression": None},
}


@contextmanager
def isolated_global_rng():
    """Snapshots and restores Python, NumPy, and PyTorch CPU/CUDA global RNG states around evaluations."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    th_cpu_state = torch.get_rng_state()
    th_cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(th_cpu_state)
        if th_cuda_state is not None:
            torch.cuda.set_rng_state_all(th_cuda_state)


def sample_categorical_isolated(logits: torch.Tensor, generator: torch.Generator) -> int:
    """Samples a discrete action from logits using an explicit torch.Generator without touching global RNG."""
    probs = torch.softmax(logits.detach().cpu(), dim=-1)
    act_tensor = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(act_tensor.item())


def compute_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_config_sha256(config_dict: Dict) -> str:
    canonical = json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def resolve_continuation_topology(
    developmental_topology: str,
    branch_name: str,
    num_agents: int = 8,
    rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, np.ndarray, Optional[List[Tuple[int, int]]]]:
    if developmental_topology not in ALLOWED_CONTINUATION_BRANCHES:
        raise ValueError(f"Unknown developmental topology: {developmental_topology}")
    valid_branches = ALLOWED_CONTINUATION_BRANCHES[developmental_topology]
    if branch_name not in valid_branches:
        raise ValueError(f"Illegal branch '{branch_name}' for topology '{developmental_topology}'.")

    fixed_pairs = valid_branches[branch_name]
    compartment_id = np.zeros(num_agents, dtype=np.int32)
    allowed_adj = np.zeros((num_agents, num_agents), dtype=np.int32)

    if developmental_topology == "persistent_dyads":
        for c_id, (a1, a2) in enumerate(fixed_pairs):
            compartment_id[a1] = c_id
            compartment_id[a2] = c_id
            allowed_adj[a1, a2] = 1
            allowed_adj[a2, a1] = 1
        return compartment_id, allowed_adj, list(fixed_pairs)
    elif developmental_topology == "reshuffled_dyads":
        assert rng is not None
        perm = rng.permutation(num_agents)
        ep_pairs = []
        for k in range(0, num_agents, 2):
            c_id = k // 2
            a1, a2 = int(perm[k]), int(perm[k + 1])
            compartment_id[a1] = c_id
            compartment_id[a2] = c_id
            allowed_adj[a1, a2] = 1
            allowed_adj[a2, a1] = 1
            ep_pairs.append((min(a1, a2), max(a1, a2)))
        return compartment_id, allowed_adj, ep_pairs
    else:
        compartment_id.fill(0)
        allowed_adj.fill(1)
        np.fill_diagonal(allowed_adj, 0)
        return compartment_id, allowed_adj, None


class VerifiedCoordinationMatrixEnvV4:
    """
    Custom 2D Visual Foraging-and-Coordination Markov Game Adaptation (v4).
    """
    DIR_VECS = [(-1, 0), (0, 1), (1, 0), (0, -1)] # 0: North (-r), 1: East (+c), 2: South (+r), 3: West (-c)

    def __init__(
        self,
        num_agents: int = 8,
        grid_size: int = 20,
        topology: str = "persistent_dyads",
        branch_name: Optional[str] = None,
        episode_length: int = 128,
        hazard_prob: float = 0.08,
        hazard_freeze_steps: int = 10,
        interaction_freeze_steps: int = 6,
        central_yield_multiplier: float = 2.5,
        resources_enabled: bool = True,
        resource_regeneration_enabled: bool = True,
        seed: int = 2026
    ):
        assert topology in ["persistent_dyads", "reshuffled_dyads", "well_mixed", "random_suppression"]
        self.num_agents = num_agents
        self.grid_size = grid_size
        self.topology = topology
        if branch_name is None:
            branch_name = {
                "persistent_dyads": "sham_original",
                "reshuffled_dyads": "continue_reshuffling",
                "well_mixed": "continue_mixing",
                "random_suppression": "continue_suppression"
            }[topology]
        self.branch_name = branch_name
        self.episode_length = episode_length
        self.hazard_prob = hazard_prob
        self.hazard_freeze_steps = hazard_freeze_steps
        self.interaction_freeze_steps = interaction_freeze_steps
        self.central_yield_multiplier = central_yield_multiplier
        self.resources_enabled = resources_enabled
        self.resource_regeneration_enabled = resource_regeneration_enabled
        self.base_seed = seed
        self.rng = np.random.default_rng(seed)

        self.hz_min = 6
        self.hz_max = 13
        self._init_sprite_palette()
        self.allowed_adj = np.zeros((num_agents, num_agents), dtype=np.int32)
        self.compartment_id = np.zeros(num_agents, dtype=np.int32)
        self.current_partner_pairs = None
        self.reset_cumulative_telemetry()
        self.reset()

    def _init_sprite_palette(self):
        self.sprites = np.zeros((10, 8, 8, 3), dtype=np.uint8)
        self.sprites[0] = np.full((8, 8, 3), 18, dtype=np.uint8)
        self.sprites[1] = np.full((8, 8, 3), 115, dtype=np.uint8)
        self.sprites[2] = np.full((8, 8, 3), [55, 22, 22], dtype=np.uint8)
        self.sprites[3] = self.sprites[0].copy(); self.sprites[3, 2:6, 2:6] = [230, 45, 45]
        self.sprites[4] = self.sprites[0].copy(); self.sprites[4, 2:6, 2:6] = [45, 220, 45]
        self.sprites[5] = self.sprites[0].copy(); self.sprites[5, 2:6, 2:6] = [50, 95, 235]
        self.sprites[6, 1:7, 1:7] = [0, 150, 150]
        self.sprites[7, 1:7, 1:7] = [0, 150, 150]; self.sprites[7, 1:3, 2:6] = [255, 255, 255]
        self.sprites[8, 1:7, 1:7] = [90, 90, 130]

    def _configure_episode_topology(self):
        if self.num_agents == 8:
            comp, adj, pairs = resolve_continuation_topology(self.topology, self.branch_name, self.num_agents, self.rng)
            self.compartment_id = comp
            self.allowed_adj = adj
            self.current_partner_pairs = pairs
        else:
            self.compartment_id = np.zeros(self.num_agents, dtype=np.int32)
            self.allowed_adj = np.ones((self.num_agents, self.num_agents), dtype=np.int32)
            np.fill_diagonal(self.allowed_adj, 0)
            self.current_partner_pairs = None

    def reset_cumulative_telemetry(self):
        self.empirical_interaction_matrix = np.zeros((self.num_agents, self.num_agents), dtype=np.float64)
        self.joint_event_matrix = np.zeros((self.num_agents, self.num_agents), dtype=np.int64)
        self.event_log = []
        self.telemetry = {
            i: {
                "total_steps": 0,
                "active_steps": 0,
                "immobilized_steps": 0,
                "true_displacement": 0.0,
                "attempted_moves": 0,
                "turn_actions": 0,
                "voluntary_hazard_entries": 0,
                "voluntary_hazard_steps": 0,
                "immobilized_in_hazard_steps": 0,
                "resources_collected_count": 0,
                "central_resources_collected": 0,
                "coordination_reward_sum": 0.0,
                "foraging_reward_sum": 0.0,
                "beams_fired": 0,
                "targeted_beams_fired": 0,
                "untargeted_beams_fired": 0,
                "in_range_eligible_steps": 0,
                "initiation_credits": 0.0,
                "received_interactions": 0.0,
                "joint_interaction_events": 0,
                "action_counts": np.zeros(8, dtype=np.int64)
            } for i in range(self.num_agents)
        }

    def _in_hazard_zone(self, r: int, c: int) -> bool:
        return (self.hz_min <= r <= self.hz_max) and (self.hz_min <= c <= self.hz_max)

    def _spawn_compartment_resources(self, c_id: int):
        self.resource_maps[c_id].fill(0)
        if not self.resources_enabled:
            return
        for _ in range(14):
            r = int(self.rng.integers(1, self.grid_size - 1))
            col = int(self.rng.integers(1, self.grid_size - 1))
            if not self._in_hazard_zone(r, col):
                self.resource_maps[c_id, r, col] = int(self.rng.integers(3, 6))
        for _ in range(10):
            r = int(self.rng.integers(self.hz_min, self.hz_max + 1))
            col = int(self.rng.integers(self.hz_min, self.hz_max + 1))
            self.resource_maps[c_id, r, col] = int(self.rng.integers(3, 6))

    def reset(self, seed: Optional[int] = None) -> Tuple[List[Dict[str, np.ndarray]], Dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self._configure_episode_topology()
        n_comp = max(self.num_agents, int(np.max(self.compartment_id)) + 1)
        self.resource_maps = np.zeros((n_comp, self.grid_size, self.grid_size), dtype=np.int32)
        for c_id in range(n_comp):
            self._spawn_compartment_resources(c_id)

        self.agent_pos = np.zeros((self.num_agents, 2), dtype=np.int32)
        self.agent_dir = np.zeros(self.num_agents, dtype=np.int32)
        self.inventories = np.zeros((self.num_agents, 3), dtype=np.float32)
        self.freeze_timers = np.zeros(self.num_agents, dtype=np.int32)

        safe_coords = [
            (r, c) for r in range(2, self.grid_size - 2) for c in range(2, self.grid_size - 2)
            if not self._in_hazard_zone(r, c)
        ]
        for i in range(self.num_agents):
            idx = int(self.rng.integers(0, len(safe_coords)))
            self.agent_pos[i] = safe_coords[idx]
            self.agent_dir[i] = int(self.rng.integers(0, 4))

        return self._get_observations(), {"allowed_adj": self.allowed_adj.copy(), "partner_pairs": self.current_partner_pairs}

    def _render_egocentric_window(self, agent_idx: int) -> np.ndarray:
        c_id = self.compartment_id[agent_idx]
        G = self.grid_size
        base_grid = np.zeros((G, G), dtype=np.int32)
        base_grid[0, :] = 1; base_grid[-1, :] = 1; base_grid[:, 0] = 1; base_grid[:, -1] = 1
        base_grid[self.hz_min:self.hz_max+1, self.hz_min:self.hz_max+1] = 2

        if self.resources_enabled:
            res_layer = self.resource_maps[c_id]
            mask_res = res_layer > 0
            base_grid[mask_res] = res_layer[mask_res]

        for j in range(self.num_agents):
            if self.compartment_id[j] == c_id:
                rj, cj = self.agent_pos[j]
                if self.freeze_timers[j] > 0:
                    base_grid[rj, cj] = 8
                elif np.sum(self.inventories[j]) >= 1.0:
                    base_grid[rj, cj] = 7
                else:
                    base_grid[rj, cj] = 6

        pad = 10
        padded = np.pad(base_grid, pad_width=pad, mode="constant", constant_values=1)
        r0, c0 = self.agent_pos[agent_idx] + pad
        heading = self.agent_dir[agent_idx]

        # Extract 11x11 local tile IDs oriented so forward is always TOP (rows 0..8, agent at row 9, col 5)
        if heading == 0: # North (-r is forward, +c is right)
            patch = padded[r0 - 9 : r0 + 2, c0 - 5 : c0 + 6]
        elif heading == 2: # South (+r is forward, -c is right)
            patch = np.rot90(padded[r0 - 1 : r0 + 10, c0 - 5 : c0 + 6], 2)
        elif heading == 1: # East (+c is forward, +r is right)
            patch = np.rot90(padded[r0 - 5 : r0 + 6, c0 - 1 : c0 + 10], 1)
        else: # West (-c is forward, -r is right)
            patch = np.rot90(padded[r0 - 5 : r0 + 6, c0 - 9 : c0 + 2], 3)

        return self.sprites[patch].transpose(0, 2, 1, 3, 4).reshape(88, 88, 3)

    def _get_observations(self) -> List[Dict[str, np.ndarray]]:
        return [{"rgb": self._render_egocentric_window(i), "inventory": self.inventories[i].copy()} for i in range(self.num_agents)]

    @staticmethod
    def compute_move_delta(heading: int, act: int) -> Tuple[int, int]:
        vecs = VerifiedCoordinationMatrixEnvV4.DIR_VECS
        if act == 1:
            return vecs[heading]
        elif act == 2:
            return (-vecs[heading][0], -vecs[heading][1])
        elif act == 3:
            return vecs[(heading - 1) % 4]
        elif act == 4:
            return vecs[(heading + 1) % 4]
        return (0, 0)

    @staticmethod
    def compute_coordination_payoff(inv_i: np.ndarray, inv_j: np.ndarray) -> float:
        norm_i = np.linalg.norm(inv_i)
        norm_j = np.linalg.norm(inv_j)
        if norm_i < 1.0 or norm_j < 1.0:
            return 0.0
        similarity = float(np.dot(inv_i, inv_j) / (norm_i * norm_j + 1e-8))
        volume_bonus = min(3.0, 0.5 * (np.sum(inv_i) + np.sum(inv_j)))
        return similarity * volume_bonus

    def _has_eligible_target_in_range(self, i: int, eligible_mask: np.ndarray) -> bool:
        """Checks if agent i is ready and has at least one ready, eligible partner j in beam range."""
        if np.sum(self.inventories[i]) < 1.0:
            return False
        c_id = self.compartment_id[i]
        ri, ci = int(self.agent_pos[i, 0]), int(self.agent_pos[i, 1])
        dr, dc = self.DIR_VECS[self.agent_dir[i]]
        beam_tiles = [(ri + s * dr, ci + s * dc) for s in range(1, 4)]
        for j in range(self.num_agents):
            if i == j or not eligible_mask[j] or self.compartment_id[j] != c_id or self.allowed_adj[i, j] == 0:
                continue
            if np.sum(self.inventories[j]) < 1.0:
                continue
            rj, cj = int(self.agent_pos[j, 0]), int(self.agent_pos[j, 1])
            if ((rj, cj) in beam_tiles) or (abs(ri - rj) + abs(ci - cj) <= 2):
                return True
        return False

    def step(self, actions: List[int]) -> Tuple[List[Dict[str, np.ndarray]], np.ndarray, bool, Dict]:
        self.step_count += 1
        rewards = np.zeros(self.num_agents, dtype=np.float32)

        active_at_step_start = (self.freeze_timers == 0)
        step_order = self.rng.permutation(self.num_agents)

        # Phase 1: Movement, Resource Collection & Hazard Shocks
        for idx in step_order:
            i = int(idx)
            tel = self.telemetry[i]
            tel["total_steps"] += 1
            r_prev, c_prev = int(self.agent_pos[i, 0]), int(self.agent_pos[i, 1])
            was_in_hz = self._in_hazard_zone(r_prev, c_prev)

            if not active_at_step_start[i]:
                self.freeze_timers[i] -= 1
                tel["immobilized_steps"] += 1
                if was_in_hz:
                    tel["immobilized_in_hazard_steps"] += 1
                tel["action_counts"][0] += 1
                continue

            tel["active_steps"] += 1
            act = int(actions[i])
            tel["action_counts"][act] += 1
            heading = int(self.agent_dir[i])

            dr, dc = 0, 0
            if act in [1, 2, 3, 4]:
                dr, dc = self.compute_move_delta(heading, act)
                tel["attempted_moves"] += 1
            elif act == 5:
                self.agent_dir[i] = (heading - 1) % 4
                tel["turn_actions"] += 1
            elif act == 6:
                self.agent_dir[i] = (heading + 1) % 4
                tel["turn_actions"] += 1

            if dr != 0 or dc != 0:
                nr, nc = r_prev + dr, c_prev + dc
                if 1 <= nr < self.grid_size - 1 and 1 <= nc < self.grid_size - 1:
                    self.agent_pos[i] = [nr, nc]
                    tel["true_displacement"] += 1.0

            r_now, c_now = int(self.agent_pos[i, 0]), int(self.agent_pos[i, 1])
            now_in_hz = self._in_hazard_zone(r_now, c_now)

            if now_in_hz:
                tel["voluntary_hazard_steps"] += 1
                if not was_in_hz:
                    tel["voluntary_hazard_entries"] += 1

            if self.resources_enabled:
                c_id = self.compartment_id[i]
                tile_val = self.resource_maps[c_id, r_now, c_now]
                if tile_val in [3, 4, 5]:
                    res_color = tile_val - 3
                    yield_amt = self.central_yield_multiplier if now_in_hz else 1.0
                    self.inventories[i, res_color] += yield_amt
                    self.resource_maps[c_id, r_now, c_now] = 0
                    forage_rew = 0.25 * yield_amt
                    rewards[i] += forage_rew
                    tel["resources_collected_count"] += 1
                    if now_in_hz:
                        tel["central_resources_collected"] += 1
                    tel["foraging_reward_sum"] += forage_rew

            if now_in_hz and self.rng.random() < self.hazard_prob:
                self.freeze_timers[i] = self.hazard_freeze_steps
                rewards[i] -= 0.30

        # Phase 2: Opportunity Tracking & Order-Independent Interaction Resolution
        eligible_to_act = active_at_step_start & (self.freeze_timers == 0)
        fired_beam = np.zeros(self.num_agents, dtype=bool)

        for idx in step_order:
            i = int(idx)
            if eligible_to_act[i]:
                has_opp = self._has_eligible_target_in_range(i, eligible_to_act)
                if has_opp:
                    self.telemetry[i]["in_range_eligible_steps"] += 1
                if int(actions[i]) == 7:
                    self.telemetry[i]["beams_fired"] += 1
                    if has_opp:
                        self.telemetry[i]["targeted_beams_fired"] += 1
                    else:
                        self.telemetry[i]["untargeted_beams_fired"] += 1
                    if self.topology == "random_suppression" and self.rng.random() < 0.5:
                        continue
                    fired_beam[i] = True

        engaged_this_step = np.zeros(self.num_agents, dtype=bool)
        for idx in step_order:
            i = int(idx)
            if not fired_beam[i] or engaged_this_step[i]:
                continue

            c_id = self.compartment_id[i]
            ri, ci = int(self.agent_pos[i, 0]), int(self.agent_pos[i, 1])
            dr, dc = self.DIR_VECS[self.agent_dir[i]]
            beam_tiles = [(ri + s * dr, ci + s * dc) for s in range(1, 4)]

            partner_order = self.rng.permutation(self.num_agents)
            for j_idx in partner_order:
                j = int(j_idx)
                if i == j or engaged_this_step[j] or self.compartment_id[j] != c_id or self.allowed_adj[i, j] == 0:
                    continue
                if not eligible_to_act[j]:
                    continue
                rj, cj = int(self.agent_pos[j, 0]), int(self.agent_pos[j, 1])
                in_range_ij = ((rj, cj) in beam_tiles) or (abs(ri - rj) + abs(ci - cj) <= 2)
                if in_range_ij:
                    coord_rew = self.compute_coordination_payoff(self.inventories[i], self.inventories[j])
                    if coord_rew > 0.0:
                        rewards[i] += coord_rew
                        rewards[j] += coord_rew
                        self.telemetry[i]["coordination_reward_sum"] += coord_rew
                        self.telemetry[j]["coordination_reward_sum"] += coord_rew

                        # Joint interaction event count increments by 1 for BOTH participants
                        self.telemetry[i]["joint_interaction_events"] += 1
                        self.telemetry[j]["joint_interaction_events"] += 1
                        self.joint_event_matrix[i, j] += 1
                        self.joint_event_matrix[j, i] += 1

                        dr_j, dc_j = self.DIR_VECS[self.agent_dir[j]]
                        beam_tiles_j = [(rj + s * dr_j, cj + s * dc_j) for s in range(1, 4)]
                        in_range_ji = ((ri, ci) in beam_tiles_j) or (abs(ri - rj) + abs(ci - cj) <= 2)

                        if fired_beam[j] and in_range_ji:
                            self.telemetry[i]["initiation_credits"] += 0.5
                            self.telemetry[j]["initiation_credits"] += 0.5
                            self.telemetry[i]["received_interactions"] += 0.5
                            self.telemetry[j]["received_interactions"] += 0.5
                            self.empirical_interaction_matrix[i, j] += 0.5
                            self.empirical_interaction_matrix[j, i] += 0.5
                            mode_str = "mutual"
                        else:
                            self.telemetry[i]["initiation_credits"] += 1.0
                            self.telemetry[j]["received_interactions"] += 1.0
                            self.empirical_interaction_matrix[i, j] += 1.0
                            mode_str = "unilateral"

                        self.event_log.append({
                            "step": self.step_count, "agent_i": i, "agent_j": j,
                            "mode": mode_str, "reward": coord_rew
                        })

                        self.inventories[i].fill(0.0)
                        self.inventories[j].fill(0.0)
                        self.freeze_timers[i] = self.interaction_freeze_steps
                        self.freeze_timers[j] = self.interaction_freeze_steps
                        engaged_this_step[i] = True
                        engaged_this_step[j] = True
                        break

        if self.resources_enabled and self.resource_regeneration_enabled and (self.step_count % 25 == 0):
            for c_id in np.unique(self.compartment_id):
                if np.sum(self.resource_maps[int(c_id)] > 0) < 10:
                    self._spawn_compartment_resources(int(c_id))

        done = (self.step_count >= self.episode_length)
        return self._get_observations(), rewards, done, {
            "telemetry": self.telemetry,
            "empirical_interaction_matrix": self.empirical_interaction_matrix.copy(),
            "joint_event_matrix": self.joint_event_matrix.copy(),
            "allowed_adj": self.allowed_adj.copy()
        }


class TabulaRasaRecurrentNetV4(nn.Module):
    def __init__(self, obs_height: int = 88, obs_width: int = 88, num_actions: int = 8, inventory_dim: int = 3):
        super().__init__()
        self.visual_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=8, stride=8),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )
        with torch.no_grad():
            conv_flat_dim = self.visual_encoder(torch.zeros(1, 3, obs_height, obs_width)).shape[1]

        self.mlp_torso = nn.Sequential(
            nn.Linear(conv_flat_dim + inventory_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        self.lstm = nn.LSTM(input_size=64, hidden_size=256, batch_first=True)
        self.policy_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions)
        )
        self.value_torso = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU()
        )
        self.plain_value_head = nn.Linear(256, 1)

    def init_hidden(self, batch_size: int = 1, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(1, batch_size, 256, device=device),
            torch.zeros(1, batch_size, 256, device=device)
        )

    def forward(
        self,
        rgb: torch.Tensor,
        inventory: torch.Tensor,
        hidden: Tuple[torch.Tensor, torch.Tensor],
        done_flags: Optional[torch.Tensor] = None
    ):
        has_time_dim = (rgb.dim() == 5)
        if not has_time_dim:
            rgb = rgb.unsqueeze(1)
            inventory = inventory.unsqueeze(1)

        B, T, H, W, C = rgb.shape
        rgb_reshaped = rgb.permute(0, 1, 4, 2, 3).reshape(B * T, C, H, W)
        inv_reshaped = inventory.reshape(B * T, -1)

        vis_feat = self.visual_encoder(rgb_reshaped)
        combined = torch.cat([vis_feat, inv_reshaped], dim=-1)
        torso_feat = self.mlp_torso(combined).reshape(B, T, 64)

        if done_flags is None or T == 1:
            lstm_out, next_hidden = self.lstm(torso_feat, hidden)
        else:
            h_curr, c_curr = hidden
            outputs = []
            reset_indices = [0] + [t + 1 for t in range(T - 1) if float(done_flags[t]) > 0.5] + [T]
            for s_idx in range(len(reset_indices) - 1):
                t_start, t_end = reset_indices[s_idx], reset_indices[s_idx + 1]
                if s_idx > 0:
                    h_curr = torch.zeros_like(h_curr)
                    c_curr = torch.zeros_like(c_curr)
                seg_out, (h_curr, c_curr) = self.lstm(torso_feat[:, t_start:t_end, :], (h_curr, c_curr))
                outputs.append(seg_out)
            lstm_out = torch.cat(outputs, dim=1)
            next_hidden = (h_curr, c_curr)

        logits = self.policy_head(lstm_out)
        val_feat = self.value_torso(lstm_out)
        unnorm_val = self.plain_value_head(val_feat).squeeze(-1)

        if not has_time_dim:
            logits = logits.squeeze(1)
            unnorm_val = unnorm_val.squeeze(1)

        return logits, unnorm_val, unnorm_val, next_hidden


def build_checkpoint_payload(
    population: List[TabulaRasaRecurrentNetV4],
    optimizers: List[torch.optim.Optimizer],
    env: VerifiedCoordinationMatrixEnvV4,
    train_torch_gen: torch.Generator,
    config_dict: Dict,
    step: int,
    tag: str,
    core_filepath: str
) -> Dict:
    """Captures full reproducible state including module hash, config hash, partner assignments, and all RNG streams."""
    return {
        "version": "4.0_confirmatory",
        "core_sha256": compute_file_sha256(core_filepath),
        "config_sha256": compute_config_sha256(config_dict),
        "config": copy.deepcopy(config_dict),
        "topology": env.topology,
        "branch_name": env.branch_name,
        "partner_pairs": copy.deepcopy(env.current_partner_pairs),
        "allowed_adj": env.allowed_adj.copy(),
        "compartment_id": env.compartment_id.copy(),
        "step": int(step),
        "tag": tag,
        "agent_states": [copy.deepcopy(net.state_dict()) for net in population],
        "optimizer_states": [copy.deepcopy(opt.state_dict()) for opt in optimizers],
        "empirical_interaction_matrix": env.empirical_interaction_matrix.copy(),
        "joint_event_matrix": env.joint_event_matrix.copy(),
        "rng_states": {
            "python_rng": random.getstate(),
            "numpy_global_rng": np.random.get_state(),
            "torch_cpu_rng": torch.get_rng_state(),
            "torch_cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "train_torch_gen_state": train_torch_gen.get_state(),
            "env_rng_state": copy.deepcopy(env.rng.bit_generator.state)
        }
    }


class FocalAssaySuiteV4:
    """
    Isolated Single-Focal-Agent Assay Suite (Steps 4 & 5 Compliant).
    Supports:
      - 'solo_exploration': Resource-free, peer-free 20x20 arena (logs locomotor activity, unique tiles, trajectories).
      - 'solo_risk_patch': Peer-free 20x20 arena with peripheral 1x vs. central 2.5x hazard patch.
      - Five Matched Social Probes (Step 5 Construct Validation):
          1. 'social_ready_matching': Ready partner in front with matching inventory [2,0,0] vs [2,0,0].
          2. 'social_no_partner': Exact same focal inventory [2,0,0] and start pos, but NO partner present.
          3. 'social_unready_partner': Partner present at same pos, but unready inventory [0,0,0] (no white headband).
          4. 'social_spatial_generalization': Ready matching partner placed at varied distances/offsets/headings.
          5. 'social_mismatched_inventory': Ready partner wearing white headband, but orthogonal inventory [0,2,0] vs [2,0,0].
    """
    def __init__(self, grid_size: int = 20):
        self.grid_size = grid_size
        self.env = VerifiedCoordinationMatrixEnvV4(num_agents=2, grid_size=grid_size, topology="persistent_dyads")

    @torch.no_grad()
    def run_focal_probe(
        self,
        focal_net: TabulaRasaRecurrentNetV4,
        probe_type: str,
        trial_steps: int = 80,
        env_seed: int = 1000,
        action_seed: int = 2000,
        record_trajectory: bool = False,
        device: str = "cpu"
    ) -> Dict:
        with isolated_global_rng():
            focal_net.eval()
            act_gen = torch.Generator(device="cpu").manual_seed(action_seed)
            env = self.env

            is_social_probe = probe_type.startswith("social_")
            if probe_type == "solo_exploration" or is_social_probe:
                env.resources_enabled = False
                env.resource_regeneration_enabled = False
                env.hazard_prob = 0.0
            elif probe_type == "solo_risk_patch":
                env.resources_enabled = True
                env.resource_regeneration_enabled = True
                env.hazard_prob = 0.10
            else:
                raise ValueError(f"Unknown probe_type: {probe_type}")

            env.reset_cumulative_telemetry()
            env.reset(seed=env_seed)

            # Configure compartment isolation and starting state BEFORE any observation is rendered
            if probe_type == "solo_exploration":
                env.compartment_id[0] = 0
                env.compartment_id[1] = 1 # Isolate dummy in separate compartment
                env.allowed_adj.fill(0)
                env.agent_pos[0] = [10, 10]
                env.agent_dir[0] = env_seed % 4
            elif probe_type == "solo_risk_patch":
                env.compartment_id[0] = 0
                env.compartment_id[1] = 1
                env.allowed_adj.fill(0)
                spawn_ring = [(5, 8), (14, 11), (8, 5), (11, 14)]
                env.agent_pos[0] = list(spawn_ring[env_seed % 4])
                env.agent_dir[0] = env_seed % 4
            elif probe_type == "social_no_partner":
                # Exact same start position, heading, and ready inventory [2,0,0] as social_ready_matching,
                # but partner is isolated in compartment 1 so NO partner is visible or present!
                env.compartment_id[0] = 0
                env.compartment_id[1] = 1
                env.allowed_adj.fill(0)
                env.agent_pos[0] = [12, 10]
                env.agent_dir[0] = 0
                env.inventories[0] = np.array([2.0, 0.0, 0.0], dtype=np.float32)
                env.inventories[1] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            elif probe_type in ["social_ready_matching", "social_unready_partner", "social_mismatched_inventory", "social_spatial_generalization"]:
                env.compartment_id[0] = 0
                env.compartment_id[1] = 0
                env.allowed_adj[0, 1] = 1
                env.allowed_adj[1, 0] = 1
                env.agent_pos[0] = [12, 10]
                env.agent_dir[0] = 0
                offset_c = -1 if (env_seed % 3 == 0) else (1 if (env_seed % 3 == 1) else 0)
                env.agent_pos[1] = [9, 10 + offset_c]

                if probe_type == "social_spatial_generalization":
                    # Vary relative distance (2 to 5 tiles ahead) and starting orientation
                    configs = [
                        ([12, 10], 0, [8, 10]),  # North, 4 tiles ahead
                        ([10, 8],  1, [10, 12]), # East, 4 tiles ahead
                        ([8, 10],  2, [12, 10]), # South, 4 tiles ahead
                        ([10, 12], 3, [10, 8]),  # West, 4 tiles ahead
                    ]
                    p0, d0, p1 = configs[env_seed % 4]
                    env.agent_pos[0] = list(p0)
                    env.agent_dir[0] = d0
                    env.agent_pos[1] = list(p1)

            hidden = focal_net.init_hidden(1, device=device)
            visited_tiles = set()
            traj_coords = []
            first_success_step = trial_steps
            peer_pixels_seen = 0
            resource_pixels_seen = 0

            for t in range(trial_steps):
                # Enforce probe-specific inventory states BEFORE observation rendering
                if probe_type == "social_no_partner":
                    if np.sum(env.inventories[0]) < 1.0 and env.freeze_timers[0] == 0:
                        env.inventories[0] = np.array([2.0, 0.0, 0.0], dtype=np.float32)
                elif probe_type in ["social_ready_matching", "social_spatial_generalization"]:
                    if np.sum(env.inventories[0]) < 1.0 and env.freeze_timers[0] == 0:
                        env.inventories[0] = np.array([2.0, 0.0, 0.0], dtype=np.float32)
                    env.inventories[1] = np.array([2.0, 0.0, 0.0], dtype=np.float32)
                elif probe_type == "social_unready_partner":
                    if np.sum(env.inventories[0]) < 1.0 and env.freeze_timers[0] == 0:
                        env.inventories[0] = np.array([2.0, 0.0, 0.0], dtype=np.float32)
                    env.inventories[1] = np.array([0.0, 0.0, 0.0], dtype=np.float32) # Unready (no headband)
                elif probe_type == "social_mismatched_inventory":
                    if np.sum(env.inventories[0]) < 1.0 and env.freeze_timers[0] == 0:
                        env.inventories[0] = np.array([2.0, 0.0, 0.0], dtype=np.float32)
                    env.inventories[1] = np.array([0.0, 2.0, 0.0], dtype=np.float32) # Ready headband, orthogonal color

                pos_tuple = (int(env.agent_pos[0, 0]), int(env.agent_pos[0, 1]))
                visited_tiles.add(pos_tuple)
                if record_trajectory:
                    traj_coords.append(pos_tuple)

                rgb0 = env._render_egocentric_window(0)
                inv0 = env.inventories[0].copy()

                # Audit egocentric pixels outside self tile (row 9, col 5 -> pixels 72:80, 40:48)
                rgb_masked = rgb0.copy()
                rgb_masked[72:80, 40:48, :] = 0
                # Peer teal pixels have [0, 150, 150]
                is_peer_px = (rgb_masked[:, :, 0] == 0) & (rgb_masked[:, :, 1] == 150) & (rgb_masked[:, :, 2] == 150)
                peer_pixels_seen += int(np.sum(is_peer_px))
                # Resource pixels have red=230, green=220, or blue=235
                is_res_px = (rgb_masked[:, :, 0] == 230) | (rgb_masked[:, :, 1] == 220) | (rgb_masked[:, :, 2] == 235)
                resource_pixels_seen += int(np.sum(is_res_px))

                rgb_t = torch.tensor(rgb0, dtype=torch.float32, device=device).unsqueeze(0) / 255.0
                inv_t = torch.tensor(inv0, dtype=torch.float32, device=device).unsqueeze(0)
                logits, _, _, hidden = focal_net(rgb_t, inv_t, hidden)
                act0 = sample_categorical_isolated(logits, act_gen)

                prev_events = env.telemetry[0]["joint_interaction_events"]
                env.step([act0, 0])
                if env.telemetry[0]["joint_interaction_events"] > prev_events and first_success_step == trial_steps:
                    first_success_step = t + 1

            tel = env.telemetry[0]
            act_s = max(1, tel["active_steps"])
            in_range_s = max(1, tel["in_range_eligible_steps"])
            p_act = tel["action_counts"] / np.sum(tel["action_counts"]).clip(min=1)
            act_ent = float(-np.sum(p_act * np.log(p_act + 1e-12)) / np.log(8.0))

            res = {
                "locomotor_activity": float(tel["true_displacement"] / act_s),
                "unique_area_coverage": float(len(visited_tiles)),
                "turn_rate": float(tel["turn_actions"] / act_s),
                "action_entropy": act_ent,
                "voluntary_hazard_occupancy": float(tel["voluntary_hazard_steps"] / act_s),
                "voluntary_hazard_entries": float(tel["voluntary_hazard_entries"]),
                "immobilized_steps": float(tel["immobilized_steps"]),
                "resources_collected": float(tel["resources_collected_count"]),
                "beams_fired_rate": float(tel["beams_fired"] / act_s),
                "targeted_beams_per_active_step": float(tel["targeted_beams_fired"] / act_s),
                "targeted_beams_when_in_range": float(tel["targeted_beams_fired"] / in_range_s) if tel["in_range_eligible_steps"] > 0 else 0.0,
                "untargeted_beams_rate": float(tel["untargeted_beams_fired"] / act_s),
                "in_range_eligible_steps": int(tel["in_range_eligible_steps"]),
                "joint_interaction_events": int(tel["joint_interaction_events"]),
                "first_interaction_success": float(1.0 if first_success_step < trial_steps else 0.0),
                "first_interaction_latency": float(first_success_step),
                "peer_pixels_seen": int(peer_pixels_seen),
                "resource_pixels_seen": int(resource_pixels_seen),
            }
            if record_trajectory:
                res["trajectory"] = traj_coords
            return res
