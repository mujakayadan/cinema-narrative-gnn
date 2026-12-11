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


@dataclass
class PreparedFilm:
    """Model-independent NumPy encoding of one film, reusable across epochs.

    Characters are indexed by first appearance. ``valid_msg`` marks edges whose endpoints
    are both already in memory at their scene (temporal mode); ``sup_temporal`` marks edges
    usable for next-scene edge-sign supervision (both endpoints on screen in the previous scene).
    """

    num_scenes: int
    num_chars: int
    feats: np.ndarray  # (T, n, 7)
    present: np.ndarray  # (T, n) bool
    tau: np.ndarray  # (T,)
    tension: np.ndarray  # (T,)
    act: np.ndarray  # (T,)
    genre_idx: int
    traj: np.ndarray  # (6,) with signed pos_delta at index 4
    e_scene: np.ndarray
    e_src: np.ndarray
    e_dst: np.ndarray
    e_type: np.ndarray
    e_sign: np.ndarray
    e_intensity: np.ndarray
    e_power: np.ndarray
    e_valid_msg: np.ndarray  # bool
    e_sup_temporal: np.ndarray  # bool


def prepare_film(film: FilmGraphSequence) -> PreparedFilm:
    """Encode a film into padded-friendly NumPy arrays (done once per film)."""
    cid_idx: dict[str, int] = {}
    for scene in film.scenes:
        for node in scene.nodes:
            cid_idx.setdefault(node.character_id, len(cid_idx))
    T, n = len(film.scenes), len(cid_idx)
    feats = np.zeros((T, n, 7), dtype=np.float32)
    present = np.zeros((T, n), dtype=bool)
    tau = np.zeros(T, dtype=np.float32)
    tension = np.zeros(T, dtype=np.float32)
    act = np.zeros(T, dtype=np.int64)
    for t, scene in enumerate(film.scenes):
        tau[t] = scene.narrative_time
        tension[t] = scene.scene_tension
        act[t] = scene.act
        for node in scene.nodes:
            i = cid_idx[node.character_id]
            traits = node.static_traits[:3] if len(node.static_traits) >= 3 else (0.0, 0.0, 0.0)
            feats[t, i] = (
                node.valence,
                node.agency,
                node.presence,
                1.0 / max(node.billing_rank, 1),
                traits[0],
                traits[1],
                traits[2],
            )
            present[t, i] = True
    first_seen = present.argmax(axis=0) if T and n else np.zeros(n, dtype=np.int64)

    rows: list[tuple[int, int, int, int, int, float, float, bool, bool]] = []
    for t, scene in enumerate(film.scenes):
        for e in scene.edges:
            s = cid_idx.get(e.source_id)
            d = cid_idx.get(e.target_id)
            if s is None or d is None:
                continue
            valid = bool(first_seen[s] <= t and first_seen[d] <= t)
            sup = bool(t >= 1 and present[t - 1, s] and present[t - 1, d])
            rows.append(
                (
                    t,
                    s,
                    d,
                    EDGE_TYPE_TO_INDEX[e.edge_type],
                    int(e.sign),
                    float(e.intensity),
                    float(e.power_asymmetry),
                    valid,
                    sup,
                )
            )
    cols = list(zip(*rows)) if rows else [()] * 9

    def _arr(i: int, dtype: Any) -> np.ndarray:
        return np.asarray(cols[i], dtype=dtype)

    # Trajectory summary (mirrors TorchNarrativeTGN._trajectory_summary_tensor)
    traj = np.zeros(6, dtype=np.float32)
    if T:
        val_by_scene = [
            float(np.mean([nd.valence for nd in s.nodes])) if s.nodes else 0.0
            for s in film.scenes
        ]
        ten_by_scene = [float(s.scene_tension) for s in film.scenes]
        pos_ratio = [
            float(np.mean([1.0 if e.sign > 0 else 0.0 for e in s.edges])) if s.edges else 0.5
            for s in film.scenes
        ]
        mentor_exit = (
            1.0
            if any(nd.archetype == "mentor" and nd.presence < 0.5 for nd in film.scenes[-1].nodes)
            else 0.0
        )
        traj[:] = [
            val_by_scene[-1] - val_by_scene[0],
            min(val_by_scene),
            max(ten_by_scene),
            ten_by_scene[-1],
            pos_ratio[-1] - pos_ratio[0],
            mentor_exit,
        ]
    return PreparedFilm(
        num_scenes=T,
        num_chars=n,
        feats=feats,
        present=present,
        tau=tau,
        tension=tension,
        act=act,
        genre_idx=GENRE_TO_INDEX[film.genre],
        traj=traj,
        e_scene=_arr(0, np.int64),
        e_src=_arr(1, np.int64),
        e_dst=_arr(2, np.int64),
        e_type=_arr(3, np.int64),
        e_sign=_arr(4, np.float32),
        e_intensity=_arr(5, np.float32),
        e_power=_arr(6, np.float32),
        e_valid_msg=_arr(7, bool),
        e_sup_temporal=_arr(8, bool),
    )


@dataclass
class NarrativeBatch:
    """Padded mini-batch tensors: nodes ``[B, T, N, D]`` plus flat sorted edge lists."""

    B: int
    T: int
    N: int
    feats: Any  # [B, T, N, 7]
    present: Any  # [B, T, N] bool
    scene_valid: Any  # [B, T] bool
    tau: Any  # [B, T]
    tension: Any  # [B, T]
    act: Any  # [B, T] long
    traj: Any  # [B, 6]
    genre: Any  # [B] long
    char_mask: Any  # [B, N] bool
    mean_feats: Any  # [B, N, 7] (static ablation)
    # Aggregation edges (sorted by scene in temporal mode); offsets are Python ints
    e_b: Any
    e_t: Any
    e_s: Any
    e_d: Any
    e_type: Any
    e_sign: Any
    e_intensity: Any
    e_power: Any
    e_src_w: Any
    e_dst_w: Any
    offsets: list[int]
    # Supervision edges: index into the aggregation edge list
    sup_idx: Any
    static: bool

    def adjacency(self) -> tuple[Any, Any]:
        """Return cooperative / adversarial masks, each ``[B, T, N, N]`` bool (src -> dst)."""
        shape = (self.B, self.T, self.N, self.N)
        coop = torch.zeros(shape, dtype=torch.bool, device=self.e_b.device)
        adv = torch.zeros_like(coop)
        pos = self.e_sign >= 0
        coop[self.e_b[pos], self.e_t[pos], self.e_s[pos], self.e_d[pos]] = True
        neg = ~pos
        adv[self.e_b[neg], self.e_t[neg], self.e_s[neg], self.e_d[neg]] = True
        return coop, adv


@dataclass
class BatchOutput:
    genre_logits: Any  # [B, G]
    film_emb: Any  # [B, genre_feat_dim]
    scene_states: Any  # [B, T, N, H]
    phase_logits: Any  # [B, T, 3] or None
    batch: NarrativeBatch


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
    # Vectorized mini-batch path
    # ------------------------------------------------------------------

    def collate(
        self,
        films: "list[FilmGraphSequence | PreparedFilm]",
    ) -> NarrativeBatch:
        """Pad a list of films into dense ``[B, T, N, D]`` tensors on the model device."""
        device = self.device
        prep = [f if isinstance(f, PreparedFilm) else prepare_film(f) for f in films]
        static = not self.use_temporal
        B = len(prep)
        T = max([p.num_scenes for p in prep] + [1])
        N = max([p.num_chars for p in prep] + [1])

        feats = np.zeros((B, T, N, 7), dtype=np.float32)
        present = np.zeros((B, T, N), dtype=bool)
        scene_valid = np.zeros((B, T), dtype=bool)
        tau = np.zeros((B, T), dtype=np.float32)
        tension = np.zeros((B, T), dtype=np.float32)
        act = np.zeros((B, T), dtype=np.int64)
        traj = np.zeros((B, 6), dtype=np.float32)
        genre = np.zeros(B, dtype=np.int64)
        char_mask = np.zeros((B, N), dtype=bool)
        mean_feats = np.zeros((B, N, 7), dtype=np.float32)
        ecols: list[list[np.ndarray]] = [[] for _ in range(11)]

        for b, p in enumerate(prep):
            t_, n_ = p.num_scenes, p.num_chars
            feats[b, :t_, :n_] = p.feats
            present[b, :t_, :n_] = p.present
            scene_valid[b, :t_] = True
            tau[b, :t_], tension[b, :t_], act[b, :t_] = p.tau, p.tension, p.act
            genre[b] = p.genre_idx
            char_mask[b, :n_] = True
            if self.use_temporal:
                traj[b] = p.traj
                if not self.use_signed_channels:
                    traj[b, 4] = 0.0
            if static and n_:
                cnt = np.maximum(p.present.sum(axis=0), 1)[:, None]
                mean_feats[b, :n_] = p.feats.sum(axis=0) / cnt
            keep = np.ones(len(p.e_scene), dtype=bool) if static else p.e_valid_msg
            sup_full = (p.e_scene >= 1) if static else p.e_sup_temporal
            sc, s, d = p.e_scene[keep], p.e_src[keep], p.e_dst[keep]
            if static:
                sw = np.ones(len(sc), dtype=np.float32)
                dw = sw
            else:
                sw = p.present[sc, s].astype(np.float32)
                dw = p.present[sc, d].astype(np.float32)
            for col, arr in enumerate(
                [
                    np.full(len(sc), b, dtype=np.int64),
                    sc,
                    s,
                    d,
                    p.e_type[keep],
                    p.e_sign[keep],
                    p.e_intensity[keep],
                    p.e_power[keep],
                    sw,
                    dw,
                    sup_full[keep],
                ]
            ):
                ecols[col].append(arr)

        def _cat(i: int, dtype: Any) -> np.ndarray:
            return (
                np.concatenate(ecols[i]).astype(dtype, copy=False)
                if ecols[i]
                else np.zeros(0, dtype=dtype)
            )

        e = [_cat(i, dt) for i, dt in enumerate(
            [np.int64] * 5 + [np.float32] * 5 + [bool]
        )]
        order = np.argsort(e[1], kind="stable") if not static else np.arange(len(e[0]))
        e = [x[order] for x in e]
        counts = np.bincount(e[1], minlength=T)[:T] if not static else np.zeros(T, dtype=np.int64)
        offsets = [0] + np.cumsum(counts).tolist()
        sup_idx = np.nonzero(e[10])[0]

        def _t(x: np.ndarray) -> "torch.Tensor":
            return torch.from_numpy(np.ascontiguousarray(x)).to(device)

        return NarrativeBatch(
            B=B,
            T=T,
            N=N,
            feats=_t(feats),
            present=_t(present),
            scene_valid=_t(scene_valid),
            tau=_t(tau),
            tension=_t(tension),
            act=_t(act),
            traj=_t(traj),
            genre=_t(genre),
            char_mask=_t(char_mask),
            mean_feats=_t(mean_feats),
            e_b=_t(e[0]),
            e_t=_t(e[1]),
            e_s=_t(e[2]),
            e_d=_t(e[3]),
            e_type=_t(e[4]),
            e_sign=_t(e[5]),
            e_intensity=_t(e[6]),
            e_power=_t(e[7]),
            e_src_w=_t(e[8]),
            e_dst_w=_t(e[9]),
            offsets=offsets,
            sup_idx=_t(sup_idx),
            static=static,
        )

    def _time_encoding_batch(self, tau: "torch.Tensor") -> "torch.Tensor":
        """phi(tau) for a ``[B, T]`` tensor -> ``[B, T, time_dim]`` (zeros without act-phase)."""
        dim = self.time_dim
        if not self.use_act_phase:
            return torch.zeros((*tau.shape, dim), dtype=torch.float32, device=tau.device)
        half = dim // 2
        idx = torch.arange(half, dtype=torch.float32, device=tau.device)
        freqs = torch.exp(-idx * math.log(100.0) / max(half, 1))
        angles = (tau * math.pi).unsqueeze(-1) * freqs
        enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if enc.shape[-1] < dim:
            enc = torch.cat([enc, enc.new_zeros((*enc.shape[:-1], dim - enc.shape[-1]))], dim=-1)
        return enc[..., :dim]

    def _aggregate_batched(
        self,
        h: "torch.Tensor",
        batch: NarrativeBatch,
        lo: int,
        hi: int,
    ) -> "torch.Tensor":
        """Signed message aggregation for edges ``[lo, hi)`` over all ``B*N`` characters."""
        B, N, H = h.shape
        hf = h.reshape(B * N, H)
        sl = slice(lo, hi)
        fs = batch.e_b[sl] * N + batch.e_s[sl]
        fd = batch.e_b[sl] * N + batch.e_d[sl]
        sign = batch.e_sign[sl]
        meta = torch.stack(
            [
                sign if self.use_signed_channels else torch.zeros_like(sign),
                batch.e_intensity[sl],
                batch.e_power[sl],
            ],
            dim=-1,
        )
        onehot = F.one_hot(batch.e_type[sl], num_classes=self.num_edge_types).to(torch.float32)
        pair_in = torch.cat([hf[fs], hf[fd], onehot, meta], dim=-1)
        if self.use_signed_channels:
            msgs = torch.where(
                (sign >= 0.0).unsqueeze(-1),
                torch.tanh(self.msg_pos(pair_in)),
                torch.tanh(self.msg_neg(pair_in)),
            )
        else:
            msgs = torch.tanh(self.msg_pos(pair_in))
        w = msgs * batch.e_intensity[sl].unsqueeze(-1)
        dw = batch.e_dst_w[sl].unsqueeze(-1)
        sw = batch.e_src_w[sl].unsqueeze(-1)
        agg = torch.zeros((B * N, H), dtype=torch.float32, device=h.device)
        deg = torch.zeros((B * N, 1), dtype=torch.float32, device=h.device)
        agg.index_add_(0, fd, w * dw)
        deg.index_add_(0, fd, dw)
        agg.index_add_(0, fs, 0.5 * w * sw)
        deg.index_add_(0, fs, sw)
        return (agg / deg.clamp(min=1.0)).view(B, N, H)

    def forward_batch(
        self,
        films: "list[FilmGraphSequence | PreparedFilm] | NarrativeBatch",
    ) -> BatchOutput:
        """Vectorized forward over a mini-batch of films.

        One batched ``GRUCell`` step over all ``B * N_max`` characters is executed per scene
        step; absent / padded characters keep their memory (and padded scenes are masked out).
        """
        batch = films if isinstance(films, NarrativeBatch) else self.collate(films)
        B, T, N = batch.B, batch.T, batch.N
        H = self.hidden_dim
        device = batch.feats.device
        zeros_h = torch.zeros((B, N, H), dtype=torch.float32, device=device)

        if batch.static:
            m1 = self._aggregate_batched(zeros_h, batch, 0, len(batch.e_b)) if len(batch.e_b) else zeros_h
            h1 = torch.tanh(self.static_proj(torch.cat([batch.mean_feats, m1], dim=-1)))
            m2 = self._aggregate_batched(h1, batch, 0, len(batch.e_b)) if len(batch.e_b) else zeros_h
            h2 = torch.tanh(self.static_proj(torch.cat([batch.mean_feats, m2], dim=-1)))
            cm = batch.char_mask.unsqueeze(-1).to(torch.float32)
            pooled = (h2 * cm).sum(1) / cm.sum(1).clamp(min=1.0)
            film_emb = torch.cat([pooled, pooled, torch.zeros_like(batch.traj)], dim=-1)
            return BatchOutput(
                genre_logits=self.genre_head(film_emb),
                film_emb=film_emb,
                scene_states=h2.unsqueeze(1).expand(B, T, N, H),
                phase_logits=None,
                batch=batch,
            )

        t_enc = self._time_encoding_batch(batch.tau)  # [B, T, D]
        h = zeros_h
        states: list[torch.Tensor] = []
        pooled_list: list[torch.Tensor] = []
        for t in range(T):
            lo, hi = batch.offsets[t], batch.offsets[t + 1]
            m_agg = self._aggregate_batched(h, batch, lo, hi) if hi > lo else zeros_h
            x_t = torch.cat(
                [batch.feats[:, t], m_agg, t_enc[:, t].unsqueeze(1).expand(B, N, -1)], dim=-1
            )
            h_next = self.gru_cell(x_t.reshape(B * N, -1), h.reshape(B * N, H)).view(B, N, H)
            pres = batch.present[:, t].unsqueeze(-1)
            h = torch.where(pres, h_next, h)
            pf = pres.to(torch.float32)
            pooled_list.append((h_next * pf).sum(1) / pf.sum(1).clamp(min=1.0))
            states.append(h)

        scene_states = torch.stack(states, dim=1)  # [B, T, N, H]
        pooled = torch.stack(pooled_list, dim=1)  # [B, T, H]
        valid = batch.scene_valid.to(torch.float32)  # [B, T]

        phase_logits = None
        if self.use_learned_phase:
            tau_val = batch.tau if self.use_act_phase else torch.zeros_like(batch.tau)
            phase_logits = self.phase_head(
                torch.cat([pooled, batch.tension.unsqueeze(-1), tau_val.unsqueeze(-1)], dim=-1)
            )

        def _wmean(weights: "torch.Tensor", denom_min: float) -> "torch.Tensor":
            return (pooled * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp(
                min=denom_min
            )

        if self.use_learned_phase:
            probs = F.softmax(phase_logits, dim=-1) * valid.unsqueeze(-1)
            act1 = _wmean(probs[..., 0], 1e-5)
            act3 = _wmean(probs[..., 2], 1e-5)
        elif not self.use_act_phase:
            act1 = act3 = _wmean(valid, 1.0)
        else:
            act1 = _wmean(valid * (batch.act == 1).to(torch.float32), 1.0)
            act3 = _wmean(valid * (batch.act == 3).to(torch.float32), 1.0)

        film_emb = torch.cat([act1, act3, batch.traj], dim=-1)
        return BatchOutput(
            genre_logits=self.genre_head(film_emb),
            film_emb=film_emb,
            scene_states=scene_states,
            phase_logits=phase_logits,
            batch=batch,
        )

    def batch_edge_logits(
        self, out: BatchOutput
    ) -> tuple["torch.Tensor | None", "torch.Tensor", "torch.Tensor"]:
        """Next-scene edge-sign logits ``[E, 2]``, targets ``[E]`` and film index ``[E]``."""
        batch = out.batch
        idx = batch.sup_idx
        if idx.numel() == 0:
            empty = torch.zeros(0, dtype=torch.long, device=idx.device)
            return None, empty, empty
        eb, et, es, ed = batch.e_b[idx], batch.e_t[idx], batch.e_s[idx], batch.e_d[idx]
        states = out.scene_states
        h_u = states[eb, et - 1, es]
        h_v = states[eb, et - 1, ed]
        t_enc = self._time_encoding_batch(batch.tau)[eb, et]
        logits = self.edge_sign_logits_batch(h_u, h_v, t_enc)
        targets = (batch.e_sign[idx] > 0).to(torch.long)
        return logits, targets, eb

    def compute_batch_loss(
        self,
        films: "list[FilmGraphSequence | PreparedFilm]",
        edge_loss_weight: float = 0.5,
        phase_loss_weight: float = 0.25,
    ) -> tuple["torch.Tensor", dict[str, float]]:
        """Batched multi-task loss; equals the mean of per-film ``compute_film_loss``."""
        out = self.forward_batch(films)
        batch = out.batch
        device = batch.feats.device
        genre_loss = F.cross_entropy(out.genre_logits, batch.genre)

        edge_loss = torch.zeros((), dtype=torch.float32, device=device)
        e_logits, e_targets, e_film = self.batch_edge_logits(out)
        if e_logits is not None:
            ce = F.cross_entropy(e_logits, e_targets, reduction="none")
            tot = torch.zeros(batch.B, dtype=torch.float32, device=device).index_add_(0, e_film, ce)
            cnt = torch.zeros(batch.B, dtype=torch.float32, device=device).index_add_(
                0, e_film, torch.ones_like(ce)
            )
            edge_loss = (tot / cnt.clamp(min=1.0)).mean()

        phase_loss = torch.zeros((), dtype=torch.float32, device=device)
        if out.phase_logits is not None:
            ce = F.cross_entropy(
                out.phase_logits.reshape(-1, 3),
                (batch.act - 1).clamp(0, 2).reshape(-1),
                reduction="none",
            ).view(batch.B, batch.T)
            v = batch.scene_valid.to(torch.float32)
            phase_loss = ((ce * v).sum(1) / v.sum(1).clamp(min=1.0)).mean()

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
    vectorized: bool = True,
) -> tuple[TorchNarrativeTGN, list[float]]:
    """Train TorchNarrativeTGN end-to-end with AdamW.

    With ``vectorized=True`` (default) each mini-batch is one padded ``forward_batch`` /
    ``backward`` pass; ``vectorized=False`` keeps the legacy film-by-film loop (benchmarking).
    """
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
    prepared = [prepare_film(f) for f in train_films] if vectorized else []
    bs = max(batch_size, 1)

    for _epoch in range(epochs):
        rng.shuffle(indices)
        epoch_loss = 0.0
        num_films = 0

        for start in range(0, len(indices), bs):
            batch_idx = indices[start : start + bs]
            optimizer.zero_grad(set_to_none=True)

            if vectorized:
                mean_batch_loss, _ = model.compute_batch_loss(
                    [prepared[i] for i in batch_idx],
                    edge_loss_weight=edge_loss_weight,
                    phase_loss_weight=phase_loss_weight,
                )
            else:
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
    batch_size: int = 64,
) -> EvaluationMetrics:
    """Evaluate genre accuracy, next-scene edge-sign accuracy, and mean coherence (batched)."""
    _require_torch()
    was_training = model.training
    model.eval()

    genre_hits = 0
    edge_hits = 0
    edge_total = 0
    coherences: list[float] = []

    try:
        with torch.no_grad():
            bs = max(batch_size, 1)
            for start in range(0, len(test_films), bs):
                chunk = test_films[start : start + bs]
                out = model.forward_batch(chunk)
                batch = out.batch
                genre_hits += int(
                    (torch.argmax(out.genre_logits, dim=-1) == batch.genre).sum().item()
                )
                e_logits, e_targets, e_film = model.batch_edge_logits(out)
                per_film = np.zeros(batch.B, dtype=np.float64)
                if e_logits is not None:
                    preds = torch.argmax(e_logits, dim=-1)
                    edge_hits += int((preds == e_targets).sum().item())
                    edge_total += int(e_targets.numel())
                    probs = F.softmax(e_logits, dim=-1).clamp(min=1e-6, max=1.0)
                    logp = torch.log(probs.gather(1, e_targets.unsqueeze(1)).squeeze(1))
                    dev = logp.device
                    tot = torch.zeros(batch.B, device=dev).index_add_(0, e_film, logp)
                    cnt = torch.zeros(batch.B, device=dev).index_add_(
                        0, e_film, torch.ones_like(logp)
                    )
                    per_film = (tot / cnt.clamp(min=1.0)).cpu().numpy().astype(np.float64)
                coherences.extend(per_film.tolist())
    finally:
        if was_training:
            model.train()

    return EvaluationMetrics(
        genre_accuracy=genre_hits / max(len(test_films), 1),
        edge_sign_accuracy=edge_hits / max(edge_total, 1),
        mean_coherence_score=float(np.mean(coherences)) if coherences else 0.0,
    )
