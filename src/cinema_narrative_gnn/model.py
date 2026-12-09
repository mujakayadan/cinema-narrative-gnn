"""NarrativeTGN: Temporal Attributed Character-Relationship Graph Neural Network."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from cinema_narrative_gnn.schema import (
    EDGE_TYPE_TO_INDEX,
    GENRE_TO_INDEX,
    EdgeType,
    FilmGraphSequence,
    Genre,
    SceneGraph,
)


def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def narrative_time_encoding(tau: float, dim: int = 8) -> np.ndarray:
    """Sinusoidal positional encoding over normalized narrative time tau in [0, 1]."""
    half = dim // 2
    freqs = np.exp(-np.arange(half, dtype=np.float64) * np.log(100.0) / max(half, 1))
    angles = tau * np.pi * freqs
    enc = np.concatenate([np.sin(angles), np.cos(angles)])
    return enc[:dim]


@dataclass
class EvaluationMetrics:
    """Evaluation summary on held-out film graph sequences."""

    genre_accuracy: float
    edge_sign_accuracy: float
    mean_coherence_score: float


class NarrativeTGN:
    """Signed temporal graph neural network with per-character recurrent memory.

    Each character maintains a latent state m_i(t) in R^hidden_dim updated per scene
    via signed relational message passing (cooperative vs. adversarial channels)
    and gated recurrent memory.
    """

    def __init__(self, hidden_dim: int = 24, seed: int = 42) -> None:
        self.hidden_dim = hidden_dim
        self.node_feat_dim = 7  # valence, agency, presence, billing_inv, + 3 static traits
        self.time_dim = 8
        self.num_edge_types = len(EdgeType)
        self.num_genres = len(Genre)

        rng = np.random.default_rng(seed)
        scale = 0.2

        msg_in_dim = hidden_dim * 2 + self.num_edge_types + 3  # sign, intensity, power_asym
        self.W_msg_pos = rng.normal(0.0, scale, size=(msg_in_dim, hidden_dim))
        self.W_msg_neg = rng.normal(0.0, scale, size=(msg_in_dim, hidden_dim))

        gru_in_dim = self.node_feat_dim + hidden_dim + self.time_dim
        self.W_z = rng.normal(0.0, scale, size=(gru_in_dim + hidden_dim, hidden_dim))
        self.W_r = rng.normal(0.0, scale, size=(gru_in_dim + hidden_dim, hidden_dim))
        self.W_h = rng.normal(0.0, scale, size=(gru_in_dim + hidden_dim, hidden_dim))

        # Film-level genre head: pools [mean_h, std_h, act1_h, act3_h] -> 4 * hidden_dim
        # Plus trajectory summary features (valence slope, tension peak, sign_flip_rate)
        self.genre_feat_dim = hidden_dim * 2 + 6
        self.W_genre = rng.normal(0.0, scale, size=(self.genre_feat_dim, self.num_genres))
        self.b_genre = np.zeros(self.num_genres, dtype=np.float64)

        # Next-scene edge sign head: [h_u, h_v, time_enc] -> 2 classes (neg=-1, pos=+1)
        edge_head_in = hidden_dim * 2 + self.time_dim
        self.W_edge = rng.normal(0.0, scale, size=(edge_head_in, 2))
        self.b_edge = np.zeros(2, dtype=np.float64)

    def _encode_node_features(self, scene: SceneGraph) -> dict[str, np.ndarray]:
        feats: dict[str, np.ndarray] = {}
        for node in scene.nodes:
            billing_inv = 1.0 / max(node.billing_rank, 1)
            traits = node.static_traits[:3] if len(node.static_traits) >= 3 else (0.0, 0.0, 0.0)
            feats[node.character_id] = np.array(
                [node.valence, node.agency, node.presence, billing_inv, *traits],
                dtype=np.float64,
            )
        return feats

    def encode_film(
        self,
        film: FilmGraphSequence,
    ) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        """Run temporal message passing across all scenes and return film embedding + states."""
        memory: dict[str, np.ndarray] = {}
        scene_states: list[dict[str, np.ndarray]] = []
        act_embeddings: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}

        for scene in film.scenes:
            node_feats = self._encode_node_features(scene)
            for cid in node_feats:
                if cid not in memory:
                    memory[cid] = np.zeros(self.hidden_dim, dtype=np.float64)

            # Signed relational message aggregation
            agg_msgs: dict[str, np.ndarray] = {
                cid: np.zeros(self.hidden_dim, dtype=np.float64) for cid in node_feats
            }
            deg_counts: dict[str, int] = {cid: 0 for cid in node_feats}

            for edge in scene.edges:
                if edge.source_id not in memory or edge.target_id not in memory:
                    continue
                etype_oh = np.zeros(self.num_edge_types, dtype=np.float64)
                etype_oh[EDGE_TYPE_TO_INDEX[edge.edge_type]] = 1.0
                edge_meta = np.array(
                    [float(edge.sign), edge.intensity, edge.power_asymmetry],
                    dtype=np.float64,
                )
                pair_in = np.concatenate(
                    [memory[edge.source_id], memory[edge.target_id], etype_oh, edge_meta]
                )
                if edge.sign >= 0:
                    msg = _tanh(pair_in @ self.W_msg_pos)
                else:
                    msg = _tanh(pair_in @ self.W_msg_neg)

                if edge.target_id in agg_msgs:
                    agg_msgs[edge.target_id] += msg * edge.intensity
                    deg_counts[edge.target_id] += 1
                if edge.source_id in agg_msgs:
                    agg_msgs[edge.source_id] += 0.5 * msg * edge.intensity
                    deg_counts[edge.source_id] += 1

            t_enc = narrative_time_encoding(scene.narrative_time, self.time_dim)
            new_state: dict[str, np.ndarray] = {}
            for cid, nfeat in node_feats.items():
                deg = max(deg_counts[cid], 1)
                m_agg = agg_msgs[cid] / deg
                x_t = np.concatenate([nfeat, m_agg, t_enc])
                h_prev = memory[cid]
                combined = np.concatenate([x_t, h_prev])
                z = _sigmoid(combined @ self.W_z)
                r = _sigmoid(combined @ self.W_r)
                h_cand = _tanh(np.concatenate([x_t, r * h_prev]) @ self.W_h)
                h_next = (1.0 - z) * h_prev + z * h_cand
                memory[cid] = h_next
                new_state[cid] = h_next

            scene_states.append(new_state)
            if new_state:
                pooled = np.mean(list(new_state.values()), axis=0)
                act_embeddings[scene.act].append(pooled)

        # Build film-level representation combining Act I and Act III states + trajectory stats
        act1 = (
            np.mean(act_embeddings[1], axis=0)
            if act_embeddings[1]
            else np.zeros(self.hidden_dim, dtype=np.float64)
        )
        act3 = (
            np.mean(act_embeddings[3], axis=0)
            if act_embeddings[3]
            else np.zeros(self.hidden_dim, dtype=np.float64)
        )
        traj_stats = self._trajectory_summary(film)
        film_emb = np.concatenate([act1, act3, traj_stats])
        return film_emb, scene_states

    @staticmethod
    def _trajectory_summary(film: FilmGraphSequence) -> np.ndarray:
        if not film.scenes:
            return np.zeros(6, dtype=np.float64)
        val_by_scene = [float(np.mean([n.valence for n in s.nodes])) for s in film.scenes]
        ten_by_scene = [s.scene_tension for s in film.scenes]
        pos_ratio_by_scene = [
            float(np.mean([1.0 if e.sign > 0 else 0.0 for e in s.edges])) if s.edges else 0.5
            for s in film.scenes
        ]
        val_delta = val_by_scene[-1] - val_by_scene[0]
        val_min = min(val_by_scene)
        ten_peak = max(ten_by_scene)
        ten_end = ten_by_scene[-1]
        pos_delta = pos_ratio_by_scene[-1] - pos_ratio_by_scene[0]
        mentor_exit = 1.0 if any(n.archetype == "mentor" and n.presence < 0.5 for n in film.scenes[-1].nodes) else 0.0
        return np.array([val_delta, val_min, ten_peak, ten_end, pos_delta, mentor_exit], dtype=np.float64)

    def predict_genre_probs(self, film: FilmGraphSequence) -> tuple[np.ndarray, np.ndarray]:
        """Return (genre_probs, film_embedding)."""
        film_emb, _ = self.encode_film(film)
        logits = film_emb @ self.W_genre + self.b_genre
        return _softmax(logits), film_emb

    def predict_edge_sign_prob(
        self,
        h_u: np.ndarray,
        h_v: np.ndarray,
        tau: float,
    ) -> np.ndarray:
        """Predict probability over [negative (-1), positive (+1)] relationship sign."""
        t_enc = narrative_time_encoding(tau, self.time_dim)
        feat = np.concatenate([h_u, h_v, t_enc])
        logits = feat @ self.W_edge + self.b_edge
        return _softmax(logits)

    def score_narrative_coherence(self, film: FilmGraphSequence) -> float:
        """Score how well a film's scene-by-scene graph adheres to learned narrative dynamics."""
        _, states = self.encode_film(film)
        if len(states) < 2:
            return 0.0
        log_probs: list[float] = []
        for idx in range(len(film.scenes) - 1):
            curr_states = states[idx]
            next_scene = film.scenes[idx + 1]
            for edge in next_scene.edges:
                if edge.source_id in curr_states and edge.target_id in curr_states:
                    probs = self.predict_edge_sign_prob(
                        curr_states[edge.source_id],
                        curr_states[edge.target_id],
                        next_scene.narrative_time,
                    )
                    target_cls = 1 if edge.sign > 0 else 0
                    log_probs.append(float(np.log(np.clip(probs[target_cls], 1e-6, 1.0))))
        return float(np.mean(log_probs)) if log_probs else 0.0


def train_narrative_tgn(
    train_films: list[FilmGraphSequence],
    epochs: int = 25,
    lr: float = 0.08,
    hidden_dim: int = 24,
    seed: int = 42,
) -> tuple[NarrativeTGN, list[float]]:
    """Train NarrativeTGN readout heads (genre + next-scene edge sign) on a film corpus."""
    model = NarrativeTGN(hidden_dim=hidden_dim, seed=seed)
    loss_history: list[float] = []

    for _epoch in range(epochs):
        total_loss = 0.0
        count = 0
        for film in train_films:
            # 1. Genre cross-entropy update
            probs, film_emb = model.predict_genre_probs(film)
            target_idx = GENRE_TO_INDEX[film.genre]
            total_loss += float(-np.log(np.clip(probs[target_idx], 1e-7, 1.0)))
            count += 1

            grad_logits = probs.copy()
            grad_logits[target_idx] -= 1.0
            model.W_genre -= lr * np.outer(film_emb, grad_logits)
            model.b_genre -= lr * grad_logits

            # 2. Next-scene edge sign update
            _, states = model.encode_film(film)
            for idx in range(len(film.scenes) - 1):
                curr_states = states[idx]
                next_scene = film.scenes[idx + 1]
                t_enc = narrative_time_encoding(next_scene.narrative_time, model.time_dim)
                for edge in next_scene.edges:
                    if edge.source_id not in curr_states or edge.target_id not in curr_states:
                        continue
                    feat = np.concatenate(
                        [curr_states[edge.source_id], curr_states[edge.target_id], t_enc]
                    )
                    e_probs = _softmax(feat @ model.W_edge + model.b_edge)
                    e_cls = 1 if edge.sign > 0 else 0
                    total_loss += float(-np.log(np.clip(e_probs[e_cls], 1e-7, 1.0)))
                    count += 1

                    g_e = e_probs.copy()
                    g_e[e_cls] -= 1.0
                    model.W_edge -= (lr * 0.1) * np.outer(feat, g_e)
                    model.b_edge -= (lr * 0.1) * g_e

        loss_history.append(total_loss / max(count, 1))

    return model, loss_history


def evaluate_model(
    model: NarrativeTGN,
    test_films: list[FilmGraphSequence],
) -> EvaluationMetrics:
    """Evaluate genre classification, next-scene edge sign accuracy, and coherence."""
    genre_hits = 0
    edge_hits = 0
    edge_total = 0
    coherences: list[float] = []

    for film in test_films:
        probs, _ = model.predict_genre_probs(film)
        pred_idx = int(np.argmax(probs))
        if pred_idx == GENRE_TO_INDEX[film.genre]:
            genre_hits += 1

        _, states = model.encode_film(film)
        for idx in range(len(film.scenes) - 1):
            curr_states = states[idx]
            next_scene = film.scenes[idx + 1]
            for edge in next_scene.edges:
                if edge.source_id not in curr_states or edge.target_id not in curr_states:
                    continue
                e_probs = model.predict_edge_sign_prob(
                    curr_states[edge.source_id],
                    curr_states[edge.target_id],
                    next_scene.narrative_time,
                )
                pred_sign = 1 if int(np.argmax(e_probs)) == 1 else -1
                if pred_sign == edge.sign:
                    edge_hits += 1
                edge_total += 1

        coherences.append(model.score_narrative_coherence(film))

    return EvaluationMetrics(
        genre_accuracy=genre_hits / max(len(test_films), 1),
        edge_sign_accuracy=edge_hits / max(edge_total, 1),
        mean_coherence_score=float(np.mean(coherences)) if coherences else 0.0,
    )
