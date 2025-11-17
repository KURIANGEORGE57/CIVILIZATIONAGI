"""
CIVILIZATIONAGI: Environment Coordinator
=========================================

GridworldEnv: The Environment that coordinates all agents and maintains
the Semantic Layer (10 Pillars of Civilization)

Layer 3: The Semantic Layer (The Vocabulary)
- Cluster A (Cooperation): Peace, Alliance, Unity, Trade
- Cluster B (Conflict): War, Betrayal, Control
- Cluster C (Development): Technology, Resources, Freedom
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from src.models import Sender, Receiver, MediatorConsensus


# The 10 Pillars of Civilization (Semantic Layer)
VOCAB = {
    0: "peace",       # Cooperation
    1: "war",         # Conflict
    2: "trade",       # Exchange/Development
    3: "alliance",    # Cooperation
    4: "betrayal",    # Conflict
    5: "technology",  # Development
    6: "resources",   # Development
    7: "freedom",     # Development
    8: "control",     # Conflict
    9: "unity"        # Cooperation
}

# Reverse mapping: Word -> ID
REVERSE_VOCAB = {v: k for k, v in VOCAB.items()}

# Semantic Clusters (Meaning Space)
SEMANTIC_CLUSTERS = {
    "Cooperation": [0, 3, 9, 2],     # Peace, Alliance, Unity, Trade
    "Conflict": [1, 4, 8],            # War, Betrayal, Control
    "Development": [5, 6, 7, 2]       # Technology, Resources, Freedom, Trade
}


class GridworldEnv:
    """
    The Supreme Environment: Coordinates senders, receivers, and mediators.

    This is the "brain" that manages the entire civilization simulation.
    """

    def __init__(
        self,
        vocab_size=10,
        embed_dim=8,
        hidden_dim=16,
        num_senders=5,
        num_receivers=5,
        num_mediators=3,
        consensus_threshold=0.66,
        device='cpu'
    ):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_senders = num_senders
        self.num_receivers = num_receivers
        self.num_mediators = num_mediators
        self.consensus_threshold = consensus_threshold
        self.device = device

        # Initialize agents
        self.senders = [
            Sender(vocab_size, embed_dim, hidden_dim).to(device)
            for _ in range(num_senders)
        ]

        self.receivers = [
            Receiver(embed_dim, vocab_size, hidden_dim).to(device)
            for _ in range(num_receivers)
        ]

        self.mediator_consensus = MediatorConsensus(
            num_mediators, embed_dim, hidden_dim, consensus_threshold
        ).to(device)

        # Vocabulary
        self.vocab = VOCAB
        self.reverse_vocab = REVERSE_VOCAB
        self.semantic_clusters = SEMANTIC_CLUSTERS

        # Statistics tracking
        self.reset_stats()

    def reset_stats(self):
        """Reset environment statistics"""
        self.stats = {
            "total_messages": 0,
            "approved_messages": 0,
            "understood_messages": 0,  # Correct sender-receiver match
            "misunderstood_messages": 0,  # Incorrect match but approved
            "rejected_messages": 0,
            "concept_usage": {i: 0 for i in range(self.vocab_size)},
            "cluster_activity": {cluster: 0 for cluster in self.semantic_clusters.keys()}
        }

    def step(
        self,
        concept_id: Optional[int] = None,
        sender_idx: int = 0,
        receiver_idx: int = 0
    ) -> Dict:
        """
        Execute one communication step (The Life Cycle).

        The Master Algorithm:
        1. Proposal (Forward Pass): Sender encodes concept
        2. Judgment (Consensus Pass): Mediators vote
        3. Understanding (Decoding Pass): Receiver decodes
        4. Learning (Backward Pass): Computed by training loop

        Args:
            concept_id: Concept to send (random if None)
            sender_idx: Index of sender agent
            receiver_idx: Index of receiver agent

        Returns:
            result: Dictionary with step results
        """
        # Step 1: The Proposal (Forward Pass)
        if concept_id is None:
            concept_id = np.random.randint(0, self.vocab_size)

        concept_tensor = torch.tensor([concept_id]).to(self.device)
        sender = self.senders[sender_idx]
        receiver = self.receivers[receiver_idx]

        # Sender encodes concept into signal
        signal = sender(concept_tensor)

        # Step 2: The Judgment (Consensus Pass)
        approved, votes, vote_count = self.mediator_consensus(signal)

        # Step 3: The Understanding (Decoding Pass)
        if approved:
            # Receiver decodes signal
            pred_concept, probs = receiver(signal, return_probs=True)
            pred_concept = pred_concept.item()

            # Check if understood correctly
            understood = (pred_concept == concept_id)
        else:
            pred_concept = None
            probs = None
            understood = False

        # Update statistics
        self._update_stats(concept_id, approved, understood)

        # Prepare result
        result = {
            "sender_concept": concept_id,
            "sender_word": self.vocab[concept_id],
            "receiver_concept": pred_concept,
            "receiver_word": self.vocab[pred_concept] if pred_concept is not None else None,
            "signal": signal.detach().cpu().numpy(),
            "mediator_approved": approved,
            "mediator_votes": votes,
            "vote_count": vote_count,
            "understood": understood,
            "probs": probs.detach().cpu().numpy() if probs is not None else None
        }

        return result

    def _update_stats(self, concept_id: int, approved: bool, understood: bool):
        """Update environment statistics"""
        self.stats["total_messages"] += 1
        self.stats["concept_usage"][concept_id] += 1

        # Find which cluster this concept belongs to
        for cluster_name, concept_ids in self.semantic_clusters.items():
            if concept_id in concept_ids:
                self.stats["cluster_activity"][cluster_name] += 1

        if approved:
            self.stats["approved_messages"] += 1
            if understood:
                self.stats["understood_messages"] += 1
            else:
                self.stats["misunderstood_messages"] += 1
        else:
            self.stats["rejected_messages"] += 1

    def get_metrics(self) -> Dict:
        """
        Get the "God View" metrics for the dashboard.

        Returns:
            metrics: Dictionary with civilization health metrics
        """
        total = self.stats["total_messages"]
        if total == 0:
            return {
                "consensus_rate": 0.0,
                "understanding_rate": 0.0,
                "misunderstanding_rate": 0.0,
                "rejection_rate": 0.0,
                "concept_distribution": {},
                "cluster_activity": {}
            }

        consensus_rate = self.stats["approved_messages"] / total
        rejection_rate = self.stats["rejected_messages"] / total

        # Among approved messages
        approved = self.stats["approved_messages"]
        if approved > 0:
            understanding_rate = self.stats["understood_messages"] / approved
            misunderstanding_rate = self.stats["misunderstood_messages"] / approved
        else:
            understanding_rate = 0.0
            misunderstanding_rate = 0.0

        metrics = {
            "consensus_rate": consensus_rate,
            "understanding_rate": understanding_rate,
            "misunderstanding_rate": misunderstanding_rate,
            "rejection_rate": rejection_rate,
            "concept_distribution": self.stats["concept_usage"],
            "cluster_activity": self.stats["cluster_activity"]
        }

        return metrics

    def get_all_parameters(self) -> List[torch.nn.Parameter]:
        """Get all trainable parameters from all agents"""
        params = []

        # Senders
        for sender in self.senders:
            params.extend(sender.parameters())

        # Receivers
        for receiver in self.receivers:
            params.extend(receiver.parameters())

        # Mediators
        params.extend(self.mediator_consensus.parameters())

        return params

    def concept_to_word(self, concept_id: int) -> str:
        """Convert concept ID to word"""
        return self.vocab.get(concept_id, "unknown")

    def word_to_concept(self, word: str) -> Optional[int]:
        """Convert word to concept ID"""
        return self.reverse_vocab.get(word.lower())

    def get_cluster(self, concept_id: int) -> Optional[str]:
        """Get semantic cluster for a concept"""
        for cluster_name, concept_ids in self.semantic_clusters.items():
            if concept_id in concept_ids:
                return cluster_name
        return None

    def reset_agent_states(self):
        """Reset internal states of all agents (for new episode)"""
        for sender in self.senders:
            sender.reset_state()

    def save_state(self, path: str):
        """Save environment state to disk"""
        state = {
            "senders": [s.state_dict() for s in self.senders],
            "receivers": [r.state_dict() for r in self.receivers],
            "mediators": self.mediator_consensus.state_dict(),
            "stats": self.stats
        }
        torch.save(state, path)

    def load_state(self, path: str):
        """Load environment state from disk"""
        state = torch.load(path, map_location=self.device)

        for i, sender in enumerate(self.senders):
            sender.load_state_dict(state["senders"][i])

        for i, receiver in enumerate(self.receivers):
            receiver.load_state_dict(state["receivers"][i])

        self.mediator_consensus.load_state_dict(state["mediators"])
        self.stats = state["stats"]


if __name__ == "__main__":
    # Test the environment
    print("=" * 60)
    print("CIVILIZATIONAGI - Environment Test")
    print("=" * 60)

    env = GridworldEnv(
        vocab_size=10,
        embed_dim=8,
        hidden_dim=16,
        num_senders=3,
        num_receivers=3,
        num_mediators=3
    )

    print(f"\nEnvironment initialized with:")
    print(f"  Senders: {env.num_senders}")
    print(f"  Receivers: {env.num_receivers}")
    print(f"  Mediators: {env.num_mediators}")
    print(f"  Vocabulary size: {env.vocab_size}")

    print("\n" + "=" * 60)
    print("Vocabulary (10 Pillars of Civilization)")
    print("=" * 60)
    for concept_id, word in env.vocab.items():
        cluster = env.get_cluster(concept_id)
        print(f"  {concept_id}: {word:12s} [{cluster}]")

    print("\n" + "=" * 60)
    print("Semantic Clusters")
    print("=" * 60)
    for cluster_name, concept_ids in env.semantic_clusters.items():
        concepts = [env.vocab[cid] for cid in concept_ids]
        print(f"  {cluster_name:15s}: {concepts}")

    print("\n" + "=" * 60)
    print("Running 10 communication steps")
    print("=" * 60)

    for i in range(10):
        result = env.step()
        print(f"\nStep {i+1}:")
        print(f"  Sender: {result['sender_word']} ({result['sender_concept']})")
        print(f"  Receiver: {result['receiver_word']} ({result['receiver_concept']})")
        print(f"  Approved: {result['mediator_approved']} (votes: {result['vote_count']}/3)")
        print(f"  Understood: {result['understood']}")

    print("\n" + "=" * 60)
    print("Environment Metrics (God View)")
    print("=" * 60)

    metrics = env.get_metrics()
    print(f"  Consensus Rate: {metrics['consensus_rate']:.1%}")
    print(f"  Understanding Rate: {metrics['understanding_rate']:.1%}")
    print(f"  Misunderstanding Rate: {metrics['misunderstanding_rate']:.1%}")
    print(f"  Rejection Rate: {metrics['rejection_rate']:.1%}")

    print("\n  Cluster Activity:")
    for cluster, count in metrics['cluster_activity'].items():
        print(f"    {cluster:15s}: {count} messages")

    print("\n" + "=" * 60)
    print("Environment test complete!")
    print("=" * 60)
