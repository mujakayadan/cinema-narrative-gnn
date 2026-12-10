"""PyTorch NarrativeTGN backend with GPU/CPU support and learned phase segmentation.

Pure PyTorch implementation of NarrativeTGN (no C++ torch-geometric wheel dependency),
preserving signed cooperative (+1) and adversarial (-1) message channels, per-character
GRU memory persisting across off-screen scenes, sinusoidal act-phase encoding phi(tau),
optional learned phase-segmentation head, genre classification, next-scene edge-sign
prediction, Narrative Critic C(G), mini-batch training, and checkpoint persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import random
from typing import Any

import numpy as np

from cinema_narrative_gnn.model import EvaluationMetrics
from cinema_narrative_gnn.schema import (
    EDGE_TYPE_TO_INDEX,
    GENRE_TO_INDEX,
    EdgeType,
    FilmGraphSequence,
    Genre,
    SceneGraph,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - handled gracefully when torch extra is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for TorchNarrativeTGN. "
            "Install it with `uv sync --extra torch` or `pip install torch`."
        )


def resolve_device(device: str | Any = "auto") -> "torch.device":
    """Resolve 'auto', 'cuda', or 'cpu' to a concrete torch.device."""
    _require_torch()
    if isinstance(device, torch.device):
        return device
    dev_str = str(device).lower()
    if dev_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(dev_str)


def torch_narrative_time_encoding(
    tau: float,
    dim: int = 8,
    device: "torch.device | None" = None,
) -> "torch.Tensor":
    """Sinusoidal positional encoding phi(tau) over normalized narrative time tau in [0, 1]."""
    _require_torch()
    half = dim // 2
    idx = torch.arange(half, dtype=torch.float32, device=device)
    freqs = torch.exp(-idx * math.log(100.0) / max(half, 1))
    angles = float(tau) * math.pi * freqs
    enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=0)
    if enc.shape[0] < dim:
        pad = torch.zeros(dim - enc.shape[0], dtype=torch.float32, device=device)
        enc = torch.cat([enc, pad], dim=0)
    return enc[:dim]


@dataclass(frozen=True)
class TorchNarrativeTGNConfig:
    """Serializable architectural configuration for TorchNarrativeTGN."""

    hidden_dim: int = 32
    time_dim: int = 8
    use_signed_channels: bool = True
    use_act_phase: bool = True
    use_temporal: bool = True
    use_learned_phase: bool = False
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "time_dim": self.time_dim,
            "use_signed_channels": self.use_signed_channels,
            "use_act_phase": self.use_act_phase,
            "use_temporal": self.use_temporal,
            "use_learned_phase": self.use_learned_phase,
            "dropout": self.dropout,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TorchNarrativeTGNConfig":
        return cls(
            hidden_dim=int(data.get("hidden_dim", 32)),
            time_dim=int(data.get("time_dim", 8)),
            use_signed_channels=bool(data.get("use_signed_channels", True)),
            use_act_phase=bool(data.get("use_act_phase", True)),
            use_temporal=bool(data.get("use_temporal", True)),
            use_learned_phase=bool(data.get("use_learned_phase", False)),
            dropout=float(data.get("dropout", 0.0)),
        )


if TORCH_AVAILABLE:
    _ModuleBase = nn.Module
else:  # pragma: no cover

    class _ModuleBase:  # type: ignore[no-redef]
        pass


class TorchNarrativeTGN(_ModuleBase):
    """Pure-PyTorch Temporal Attributed Character-Relationship GNN.

    Supports both end-to-end differentiable forward passes (for GPU/CPU training)
    and duck-typed NumPy inference methods matching ``NarrativeTGN`` so it plugs
    directly into ``evaluate_model`` and ``compile_video_conditioning_plan``.
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        time_dim: int = 8,
        use_signed_channels: bool = True,
        use_act_phase: bool = True,
        use_temporal: bool = True,
        use_learned_phase: bool = False,
        dropout: float = 0.0,
        seed: int | None = 42,
    ) -> None:
        _require_torch()
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)

        self.config = TorchNarrativeTGNConfig(
            hidden_dim=hidden_dim,
            time_dim=time_dim,
            use_signed_channels=use_signed_channels,
            use_act_phase=use_act_phase,
            use_temporal=use_temporal,
            use_learned_phase=use_learned_phase,
            dropout=dropout,
        )
        self.hidden_dim = hidden_dim
        self.node_feat_dim = 7  # valence, agency, presence, billing_inv, + 3 static traits
        self.time_dim = time_dim
        self.num_edge_types = len(EdgeType)
        self.num_genres = len(Genre)
        self.use_signed_channels = use_signed_channels
        self.use_act_phase = use_act_phase
        self.use_temporal = use_temporal
        self.use_learned_phase = use_learned_phase

        # Signed relational message encoders: cooperative (+1) and adversarial (-1)
        msg_in_dim = hidden_dim * 2 + self.num_edge_types + 3  # sign, intensity, power_asym
        self.msg_pos = nn.Linear(msg_in_dim, hidden_dim)
        self.msg_neg = nn.Linear(msg_in_dim, hidden_dim)

        # Per-character recurrent memory (GRUCell) or static node projection
        gru_in_dim = self.node_feat_dim + hidden_dim + self.time_dim
        self.gru_cell = nn.GRUCell(gru_in_dim, hidden_dim)
        self.static_proj = nn.Linear(self.node_feat_dim + hidden_dim, hidden_dim)

        # Optional learned 3-act phase-segmentation head
        # Input: pooled scene representation + [scene_tension, tau]
        self.phase_head = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 3),
        )

        # Film-level genre classification head: [act1_h, act3_h, traj_stats(6)]
        self.genre_feat_dim = hidden_dim * 2 + 6
        self.genre_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.genre_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_genres),
        )

        # Next-scene edge-sign prediction head: [h_u, h_v, phi(tau)] -> 2 classes (neg, pos)
        edge_head_in = hidden_dim * 2 + self.time_dim
        self.edge_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(edge_head_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    @property
    def device(self) -> "torch.device":
        return next(self.parameters()).device

    @staticmethod
    def _encode_node_features_tensor(
        scene: SceneGraph,
        device: "torch.device",
    ) -> tuple[list[str], "torch.Tensor"]:
        cids: list[str] = []
        rows: list[list[float]] = []
        for node in scene.nodes:
            billing_inv = 1.0 / max(node.billing_rank, 1)
            traits = node.static_traits[:3] if len(node.static_traits) >= 3 else (0.0, 0.0, 0.0)
            cids.append(node.character_id)
            rows.append(
                [
                    float(node.valence),
                    float(node.agency),
                    float(node.presence),
                    float(billing_inv),
                    float(traits[0]),
                    float(traits[1]),
                    float(traits[2]),
                ]
            )
        if not rows:
            return cids, torch.zeros((0, 7), dtype=torch.float32, device=device)
        return cids, torch.tensor(rows, dtype=torch.float32, device=device)

    def _aggregate_messages(
        self,
        scene_edges: list[Any],
        cids: list[str],
        memory: dict[str, "torch.Tensor"],
        device: "torch.device",
    ) -> "torch.Tensor":
        num_nodes = len(cids)
        if num_nodes == 0:
            return torch.zeros((0, self.hidden_dim), dtype=torch.float32, device=device)

        cid_to_local = {cid: idx for idx, cid in enumerate(cids)}
        src_states: list[torch.Tensor] = []
        dst_states: list[torch.Tensor] = []
        etype_indices: list[int] = []
        edge_metas: list[list[float]] = []
        signs: list[int] = []
        intensities: list[float] = []
        src_locals: list[int] = []
        dst_locals: list[int] = []

        for edge in scene_edges:
            if edge.source_id not in memory or edge.target_id not in memory:
                continue
            src_states.append(memory[edge.source_id])
            dst_states.append(memory[edge.target_id])
            etype_indices.append(EDGE_TYPE_TO_INDEX[edge.edge_type])
            eff_sign = float(edge.sign) if self.use_signed_channels else 0.0
            edge_metas.append([eff_sign, float(edge.intensity), float(edge.power_asymmetry)])
            signs.append(int(edge.sign))
            intensities.append(float(edge.intensity))
            src_locals.append(cid_to_local.get(edge.source_id, -1))
            dst_locals.append(cid_to_local.get(edge.target_id, -1))

        if not src_states:
            return torch.zeros((num_nodes, self.hidden_dim), dtype=torch.float32, device=device)

        h_src = torch.stack(src_states, dim=0)
        h_dst = torch.stack(dst_states, dim=0)
        etype_oh = F.one_hot(
            torch.tensor(etype_indices, dtype=torch.long, device=device),
            num_classes=self.num_edge_types,
        ).to(dtype=torch.float32)
        meta_t = torch.tensor(edge_metas, dtype=torch.float32, device=device)
        pair_in = torch.cat([h_src, h_dst, etype_oh, meta_t], dim=-1)

        if self.use_signed_channels:
            pos_msg = torch.tanh(self.msg_pos(pair_in))
            neg_msg = torch.tanh(self.msg_neg(pair_in))
            sign_mask = (torch.tensor(signs, dtype=torch.float32, device=device) >= 0.0).unsqueeze(
                -1
            )
            msgs = torch.where(sign_mask, pos_msg, neg_msg)
        else:
            msgs = torch.tanh(self.msg_pos(pair_in))

        intensity_t = torch.tensor(intensities, dtype=torch.float32, device=device).unsqueeze(-1)
        weighted_msgs = msgs * intensity_t

        agg = torch.zeros((num_nodes, self.hidden_dim), dtype=torch.float32, device=device)
        deg = torch.zeros((num_nodes, 1), dtype=torch.float32, device=device)

        dst_idx = torch.tensor(dst_locals, dtype=torch.long, device=device)
        valid_dst = dst_idx >= 0
        if valid_dst.any():
            v_dst = dst_idx[valid_dst]
            agg.index_add_(0, v_dst, weighted_msgs[valid_dst])
            deg.index_add_(0, v_dst, torch.ones((v_dst.shape[0], 1), device=device))

        src_idx = torch.tensor(src_locals, dtype=torch.long, device=device)
        valid_src = src_idx >= 0
        if valid_src.any():
            v_src = src_idx[valid_src]
            agg.index_add_(0, v_src, 0.5 * weighted_msgs[valid_src])
            deg.index_add_(0, v_src, torch.ones((v_src.shape[0], 1), device=device))

        return agg / deg.clamp(min=1.0)

    def _trajectory_summary_tensor(
        self,
        film: FilmGraphSequence,
        device: "torch.device",
    ) -> "torch.Tensor":
        if not film.scenes or not self.use_temporal:
            return torch.zeros(6, dtype=torch.float32, device=device)

        val_by_scene = [
            float(np.mean([n.valence for n in s.nodes])) if s.nodes else 0.0 for s in film.scenes
        ]
        ten_by_scene = [float(s.scene_tension) for s in film.scenes]
        if self.use_signed_channels:
            pos_ratio_by_scene = [
                float(np.mean([1.0 if e.sign > 0 else 0.0 for e in s.edges])) if s.edges else 0.5
                for s in film.scenes
            ]
            pos_delta = pos_ratio_by_scene[-1] - pos_ratio_by_scene[0]
        else:
            pos_delta = 0.0

        val_delta = val_by_scene[-1] - val_by_scene[0]
        val_min = min(val_by_scene)
        ten_peak = max(ten_by_scene)
        ten_end = ten_by_scene[-1]
        mentor_exit = (
            1.0
            if any(n.archetype == "mentor" and n.presence < 0.5 for n in film.scenes[-1].nodes)
            else 0.0
        )
        return torch.tensor(
            [val_delta, val_min, ten_peak, ten_end, pos_delta, mentor_exit],
            dtype=torch.float32,
            device=device,
        )

    def _forward_static(
        self,
        film: FilmGraphSequence,
        device: "torch.device",
    ) -> tuple[
        "torch.Tensor",
        list[dict[str, "torch.Tensor"]],
        "torch.Tensor",
        list["torch.Tensor"],
    ]:
        """Static GNN ablation: collapses all scenes into a single aggregated graph."""
        # Aggregate node features by mean across all scenes
        node_accum: dict[str, list[list[float]]] = {}
        all_edges: list[Any] = []
        for scene in film.scenes:
            for node in scene.nodes:
                billing_inv = 1.0 / max(node.billing_rank, 1)
                traits = (
                    node.static_traits[:3] if len(node.static_traits) >= 3 else (0.0, 0.0, 0.0)
                )
                node_accum.setdefault(node.character_id, []).append(
                    [
                        float(node.valence),
                        float(node.agency),
                        float(node.presence),
                        float(billing_inv),
                        float(traits[0]),
                        float(traits[1]),
                        float(traits[2]),
                    ]
                )
            all_edges.extend(scene.edges)

        cids = list(node_accum.keys())
        if not cids:
            zero_emb = torch.zeros(self.genre_feat_dim, dtype=torch.float32, device=device)
            genre_logits = self.genre_head(zero_emb)
            return genre_logits, [{} for _ in film.scenes], zero_emb, []

        mean_feats = torch.tensor(
            [np.mean(node_accum[cid], axis=0).tolist() for cid in cids],
            dtype=torch.float32,
            device=device,
        )
        # Two-hop static message passing with zero initial memory
        memory = {
            cid: torch.zeros(self.hidden_dim, dtype=torch.float32, device=device) for cid in cids
        }
        m_agg = self._aggregate_messages(all_edges, cids, memory, device)
        h_static = torch.tanh(self.static_proj(torch.cat([mean_feats, m_agg], dim=-1)))
        static_state = {cid: h_static[i] for i, cid in enumerate(cids)}

        # Second hop using static states
        m_agg2 = self._aggregate_messages(all_edges, cids, static_state, device)
        h_static2 = torch.tanh(self.static_proj(torch.cat([mean_feats, m_agg2], dim=-1)))
        final_state = {cid: h_static2[i] for i, cid in enumerate(cids)}

        pooled = h_static2.mean(dim=0)
        traj_zeros = torch.zeros(6, dtype=torch.float32, device=device)
        film_emb = torch.cat([pooled, pooled, traj_zeros], dim=0)
        genre_logits = self.genre_head(film_emb)
        scene_states = [final_state for _ in film.scenes]
        return genre_logits, scene_states, film_emb, []

    def forward_film(
        self,
        film: FilmGraphSequence,
    ) -> tuple[
        "torch.Tensor",
        list[dict[str, "torch.Tensor"]],
        "torch.Tensor",
        list["torch.Tensor"],
    ]:
        """Differentiable forward pass over a full film graph sequence.

        Returns:
            genre_logits: Tensor of shape (num_genres,)
            scene_states: List of dicts mapping character_id -> hidden Tensor (hidden_dim,)
            film_emb: Tensor of shape (genre_feat_dim,)
            phase_logits_list: Per-scene 3-act phase logits (non-empty when use_learned_phase=True)
        """
        device = self.device
        if not self.use_temporal:
            return self._forward_static(film, device)

        memory: dict[str, torch.Tensor] = {}
        scene_states: list[dict[str, torch.Tensor]] = []
        pooled_scenes: list[torch.Tensor] = []
        scene_acts: list[int] = []
        phase_logits_list: list[torch.Tensor] = []

        for scene in film.scenes:
            cids, node_feats = self._encode_node_features_tensor(scene, device)
            for cid in cids:
                if cid not in memory:
                    memory[cid] = torch.zeros(self.hidden_dim, dtype=torch.float32, device=device)

            if cids:
                m_agg = self._aggregate_messages(scene.edges, cids, memory, device)
                if self.use_act_phase:
                    t_enc = torch_narrative_time_encoding(
                        scene.narrative_time, self.time_dim, device=device
                    )
                else:
                    t_enc = torch.zeros(self.time_dim, dtype=torch.float32, device=device)
                t_rep = t_enc.unsqueeze(0).expand(len(cids), -1)
                x_t = torch.cat([node_feats, m_agg, t_rep], dim=-1)
                h_prev = torch.stack([memory[cid] for cid in cids], dim=0)
                h_next = self.gru_cell(x_t, h_prev)

                new_state: dict[str, torch.Tensor] = {}
                for i, cid in enumerate(cids):
                    memory[cid] = h_next[i]
                    new_state[cid] = h_next[i]
                pooled = h_next.mean(dim=0)
            else:
                new_state = {}
                pooled = torch.zeros(self.hidden_dim, dtype=torch.float32, device=device)

            scene_states.append(new_state)
            pooled_scenes.append(pooled)
            scene_acts.append(scene.act)

            if self.use_learned_phase:
                tau_val = float(scene.narrative_time) if self.use_act_phase else 0.0
                phase_in = torch.cat(
                    [
                        pooled,
                        torch.tensor(
                            [float(scene.scene_tension), tau_val],
                            dtype=torch.float32,
                            device=device,
                        ),
                    ],
                    dim=0,
                )
                phase_logits_list.append(self.phase_head(phase_in))

        if not pooled_scenes:
            act1 = torch.zeros(self.hidden_dim, dtype=torch.float32, device=device)
            act3 = torch.zeros(self.hidden_dim, dtype=torch.float32, device=device)
        elif self.use_learned_phase and phase_logits_list:
            stacked = torch.stack(pooled_scenes, dim=0)  # (T, H)
            phase_probs = F.softmax(torch.stack(phase_logits_list, dim=0), dim=-1)  # (T, 3)
            w1 = phase_probs[:, 0:1]
            w3 = phase_probs[:, 2:3]
            act1 = (stacked * w1).sum(dim=0) / w1.sum().clamp(min=1e-5)
            act3 = (stacked * w3).sum(dim=0) / w3.sum().clamp(min=1e-5)
        elif not self.use_act_phase:
            # Without act-phase awareness, pool globally across all scenes
            global_pool = torch.stack(pooled_scenes, dim=0).mean(dim=0)
            act1 = global_pool
            act3 = global_pool
        else:
            act1_list = [p for p, a in zip(pooled_scenes, scene_acts) if a == 1]
            act3_list = [p for p, a in zip(pooled_scenes, scene_acts) if a == 3]
            act1 = (
                torch.stack(act1_list, dim=0).mean(dim=0)
                if act1_list
                else torch.zeros(self.hidden_dim, dtype=torch.float32, device=device)
            )
            act3 = (
                torch.stack(act3_list, dim=0).mean(dim=0)
                if act3_list
                else torch.zeros(self.hidden_dim, dtype=torch.float32, device=device)
            )

        traj_stats = self._trajectory_summary_tensor(film, device)
        film_emb = torch.cat([act1, act3, traj_stats], dim=0)
        genre_logits = self.genre_head(film_emb)
        return genre_logits, scene_states, film_emb, phase_logits_list

    def edge_sign_logits_batch(
        self,
        h_u: "torch.Tensor",
        h_v: "torch.Tensor",
        t_enc: "torch.Tensor",
    ) -> "torch.Tensor":
        """Predict next-scene edge-sign logits for a batch of edges."""
        feat = torch.cat([h_u, h_v, t_enc], dim=-1)
        return self.edge_head(feat)

    def compute_film_loss(
        self,
        film: FilmGraphSequence,
        edge_loss_weight: float = 0.5,
        phase_loss_weight: float = 0.25,
    ) -> tuple["torch.Tensor", dict[str, float]]:
        """Compute multi-task loss (genre + next-scene edge sign + optional phase head)."""
        device = self.device
        genre_logits, scene_states, _, phase_logits_list = self.forward_film(film)

        target_genre = torch.tensor(GENRE_TO_INDEX[film.genre], dtype=torch.long, device=device)
        genre_loss = F.cross_entropy(genre_logits.unsqueeze(0), target_genre.unsqueeze(0))

        # Next-scene edge sign supervision
        edge_u: list[torch.Tensor] = []
        edge_v: list[torch.Tensor] = []
        edge_t: list[torch.Tensor] = []
        edge_targets: list[int] = []

        for idx in range(len(film.scenes) - 1):
            curr_states = scene_states[idx]
            next_scene = film.scenes[idx + 1]
            if self.use_act_phase:
                t_enc = torch_narrative_time_encoding(
                    next_scene.narrative_time, self.time_dim, device=device
                )
            else:
                t_enc = torch.zeros(self.time_dim, dtype=torch.float32, device=device)
            for edge in next_scene.edges:
                if edge.source_id in curr_states and edge.target_id in curr_states:
                    edge_u.append(curr_states[edge.source_id])
                    edge_v.append(curr_states[edge.target_id])
                    edge_t.append(t_enc)
                    edge_targets.append(1 if edge.sign > 0 else 0)

        if edge_u:
            e_logits = self.edge_sign_logits_batch(
                torch.stack(edge_u, dim=0),
                torch.stack(edge_v, dim=0),
                torch.stack(edge_t, dim=0),
            )
            e_target_t = torch.tensor(edge_targets, dtype=torch.long, device=device)
            edge_loss = F.cross_entropy(e_logits, e_target_t)
        else:
            edge_loss = torch.zeros((), dtype=torch.float32, device=device)

        phase_loss = torch.zeros((), dtype=torch.float32, device=device)
        if self.use_learned_phase and phase_logits_list:
            p_logits = torch.stack(phase_logits_list, dim=0)
            p_targets = torch.tensor(
                [max(0, min(2, s.act - 1)) for s in film.scenes],
                dtype=torch.long,
                device=device,
            )
            phase_loss = F.cross_entropy(p_logits, p_targets)

        total = genre_loss + edge_loss_weight * edge_loss + phase_loss_weight * phase_loss
        return total, {
            "total": float(total.detach().item()),
            "genre": float(genre_loss.detach().item()),
            "edge": float(edge_loss.detach().item()),
            "phase": float(phase_loss.detach().item()),
        }

    # ------------------------------------------------------------------
    # NarrativeTGN-compatible NumPy inference interface
    # ------------------------------------------------------------------

    @torch.no_grad() if TORCH_AVAILABLE else (lambda fn: fn)  # type: ignore[misc]
    def encode_film(
        self,
        film: FilmGraphSequence,
    ) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        """Run forward pass and return NumPy (film_embedding, scene_states)."""
        was_training = self.training
        self.eval()
        try:
            _, scene_states, film_emb, _ = self.forward_film(film)
            np_emb = film_emb.detach().cpu().numpy().astype(np.float64)
            np_states = [
                {cid: t.detach().cpu().numpy().astype(np.float64) for cid, t in st.items()}
                for st in scene_states
            ]
            return np_emb, np_states
        finally:
            if was_training:
                self.train()

    @torch.no_grad() if TORCH_AVAILABLE else (lambda fn: fn)  # type: ignore[misc]
    def predict_genre_probs(
        self,
        film: FilmGraphSequence,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (genre_probs, film_embedding) as NumPy arrays."""
        was_training = self.training
        self.eval()
        try:
            genre_logits, _, film_emb, _ = self.forward_film(film)
            probs = F.softmax(genre_logits, dim=-1).detach().cpu().numpy().astype(np.float64)
            np_emb = film_emb.detach().cpu().numpy().astype(np.float64)
            return probs, np_emb
        finally:
            if was_training:
                self.train()

    @torch.no_grad() if TORCH_AVAILABLE else (lambda fn: fn)  # type: ignore[misc]
    def predict_phase_probs(self, film: FilmGraphSequence) -> np.ndarray:
        """Return per-scene 3-act phase probabilities (T, 3) when use_learned_phase=True."""
        was_training = self.training
        self.eval()
        try:
            _, _, _, phase_logits_list = self.forward_film(film)
            if not phase_logits_list:
                return np.zeros((len(film.scenes), 3), dtype=np.float64)
            probs = F.softmax(torch.stack(phase_logits_list, dim=0), dim=-1)
            return probs.detach().cpu().numpy().astype(np.float64)
        finally:
            if was_training:
                self.train()

    @torch.no_grad() if TORCH_AVAILABLE else (lambda fn: fn)  # type: ignore[misc]
    def predict_edge_sign_prob(
        self,
        h_u: np.ndarray,
        h_v: np.ndarray,
        tau: float,
    ) -> np.ndarray:
        """Predict probability over [negative (-1), positive (+1)] relationship sign."""
        was_training = self.training
        self.eval()
        try:
            device = self.device
            u_t = torch.as_tensor(h_u, dtype=torch.float32, device=device)
            v_t = torch.as_tensor(h_v, dtype=torch.float32, device=device)
            if self.use_act_phase:
                t_enc = torch_narrative_time_encoding(tau, self.time_dim, device=device)
            else:
                t_enc = torch.zeros(self.time_dim, dtype=torch.float32, device=device)
            logits = self.edge_head(torch.cat([u_t, v_t, t_enc], dim=-1))
            return F.softmax(logits, dim=-1).detach().cpu().numpy().astype(np.float64)
        finally:
            if was_training:
                self.train()

    @torch.no_grad() if TORCH_AVAILABLE else (lambda fn: fn)  # type: ignore[misc]
    def score_narrative_coherence(self, film: FilmGraphSequence) -> float:
        """Narrative Critic C(G): mean log-probability of next-scene edge signs."""
        was_training = self.training
        self.eval()
        try:
            device = self.device
            _, scene_states, _, _ = self.forward_film(film)
            if len(scene_states) < 2:
                return 0.0

            edge_u: list[torch.Tensor] = []
            edge_v: list[torch.Tensor] = []
            edge_t: list[torch.Tensor] = []
            targets: list[int] = []

            for idx in range(len(film.scenes) - 1):
                curr_states = scene_states[idx]
                next_scene = film.scenes[idx + 1]
                if self.use_act_phase:
                    t_enc = torch_narrative_time_encoding(
                        next_scene.narrative_time, self.time_dim, device=device
                    )
                else:
                    t_enc = torch.zeros(self.time_dim, dtype=torch.float32, device=device)
                for edge in next_scene.edges:
                    if edge.source_id in curr_states and edge.target_id in curr_states:
                        edge_u.append(curr_states[edge.source_id])
                        edge_v.append(curr_states[edge.target_id])
                        edge_t.append(t_enc)
                        targets.append(1 if edge.sign > 0 else 0)

            if not edge_u:
                return 0.0

            logits = self.edge_sign_logits_batch(
                torch.stack(edge_u, dim=0),
                torch.stack(edge_v, dim=0),
                torch.stack(edge_t, dim=0),
            )
            probs = F.softmax(logits, dim=-1).clamp(min=1e-6, max=1.0)
            target_t = torch.tensor(targets, dtype=torch.long, device=device)
            chosen = probs.gather(1, target_t.unsqueeze(1)).squeeze(1)
            return float(torch.log(chosen).mean().item())
        finally:
            if was_training:
                self.train()

    # ------------------------------------------------------------------
    # Checkpoint persistence
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save model weights, architecture config, and optional metadata."""
        _require_torch()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": self.config.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | Any = "auto",
    ) -> tuple["TorchNarrativeTGN", dict[str, Any]]:
        """Restore a TorchNarrativeTGN checkpoint onto the requested device."""
        _require_torch()
        target_device = resolve_device(device)
        payload = torch.load(Path(path), map_location=target_device, weights_only=True)
        cfg = TorchNarrativeTGNConfig.from_dict(payload["config"])
        model = cls(
            hidden_dim=cfg.hidden_dim,
            time_dim=cfg.time_dim,
            use_signed_channels=cfg.use_signed_channels,
            use_act_phase=cfg.use_act_phase,
            use_temporal=cfg.use_temporal,
            use_learned_phase=cfg.use_learned_phase,
            dropout=cfg.dropout,
            seed=None,
        )
        model.load_state_dict(payload["state_dict"])
        model.to(target_device)
        model.eval()
        return model, dict(payload.get("metadata", {}))


def train_torch_narrative_tgn(
    train_films: list[FilmGraphSequence],
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 32,
    edge_loss_weight: float = 0.5,
    phase_loss_weight: float = 0.25,
    grad_clip: float = 2.0,
    use_signed_channels: bool = True,
    use_act_phase: bool = True,
    use_temporal: bool = True,
    use_learned_phase: bool = False,
    dropout: float = 0.0,
    seed: int = 42,
    device: str | Any = "auto",
    model: TorchNarrativeTGN | None = None,
) -> tuple[TorchNarrativeTGN, list[float]]:
    """Train TorchNarrativeTGN end-to-end with AdamW and mini-batch gradient accumulation."""
    _require_torch()
    target_device = resolve_device(device)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if model is None:
        model = TorchNarrativeTGN(
            hidden_dim=hidden_dim,
            use_signed_channels=use_signed_channels,
            use_act_phase=use_act_phase,
            use_temporal=use_temporal,
            use_learned_phase=use_learned_phase,
            dropout=dropout,
            seed=seed,
        )
    model.to(target_device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_history: list[float] = []
    indices = list(range(len(train_films)))
    rng = random.Random(seed)

    for _epoch in range(epochs):
        rng.shuffle(indices)
        epoch_loss = 0.0
        num_films = 0

        for start in range(0, len(indices), max(batch_size, 1)):
            batch_idx = indices[start : start + max(batch_size, 1)]
            optimizer.zero_grad(set_to_none=True)
            batch_losses: list[torch.Tensor] = []

            for i in batch_idx:
                film_loss, _ = model.compute_film_loss(
                    train_films[i],
                    edge_loss_weight=edge_loss_weight,
                    phase_loss_weight=phase_loss_weight,
                )
                batch_losses.append(film_loss)

            mean_batch_loss = torch.stack(batch_losses).mean()
            mean_batch_loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            epoch_loss += float(mean_batch_loss.detach().item()) * len(batch_idx)
            num_films += len(batch_idx)

        loss_history.append(epoch_loss / max(num_films, 1))

    model.eval()
    return model, loss_history


def evaluate_torch_model(
    model: TorchNarrativeTGN,
    test_films: list[FilmGraphSequence],
) -> EvaluationMetrics:
    """Evaluate genre accuracy, next-scene edge-sign accuracy, and mean coherence."""
    _require_torch()
    was_training = model.training
    model.eval()

    genre_hits = 0
    edge_hits = 0
    edge_total = 0
    coherences: list[float] = []

    try:
        with torch.no_grad():
            device = model.device
            for film in test_films:
                genre_logits, scene_states, _, _ = model.forward_film(film)
                pred_idx = int(torch.argmax(genre_logits).item())
                if pred_idx == GENRE_TO_INDEX[film.genre]:
                    genre_hits += 1

                edge_u: list[torch.Tensor] = []
                edge_v: list[torch.Tensor] = []
                edge_t: list[torch.Tensor] = []
                targets: list[int] = []

                for idx in range(len(film.scenes) - 1):
                    curr_states = scene_states[idx]
                    next_scene = film.scenes[idx + 1]
                    if model.use_act_phase:
                        t_enc = torch_narrative_time_encoding(
                            next_scene.narrative_time, model.time_dim, device=device
                        )
                    else:
                        t_enc = torch.zeros(model.time_dim, dtype=torch.float32, device=device)
                    for edge in next_scene.edges:
                        if edge.source_id in curr_states and edge.target_id in curr_states:
                            edge_u.append(curr_states[edge.source_id])
                            edge_v.append(curr_states[edge.target_id])
                            edge_t.append(t_enc)
                            targets.append(1 if edge.sign > 0 else 0)

                if edge_u:
                    e_logits = model.edge_sign_logits_batch(
                        torch.stack(edge_u, dim=0),
                        torch.stack(edge_v, dim=0),
                        torch.stack(edge_t, dim=0),
                    )
                    preds = torch.argmax(e_logits, dim=-1)
                    target_t = torch.tensor(targets, dtype=torch.long, device=device)
                    edge_hits += int((preds == target_t).sum().item())
                    edge_total += len(targets)

                    probs = F.softmax(e_logits, dim=-1).clamp(min=1e-6, max=1.0)
                    chosen = probs.gather(1, target_t.unsqueeze(1)).squeeze(1)
                    coherences.append(float(torch.log(chosen).mean().item()))
                else:
                    coherences.append(0.0)
    finally:
        if was_training:
            model.train()

    return EvaluationMetrics(
        genre_accuracy=genre_hits / max(len(test_films), 1),
        edge_sign_accuracy=edge_hits / max(edge_total, 1),
        mean_coherence_score=float(np.mean(coherences)) if coherences else 0.0,
    )
