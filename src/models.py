"""
CIVILIZATIONAGI: Neural Network Architectures
==============================================

The Ultimate "Emergent Consensus" System - Advanced Neural Components

Layer 1: Cognitive Layer (Agents with RNN/Transformer + Attention)
Layer 2: Governance Layer (Adversarial Mediators as Discriminators)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Sender(nn.Module):
    """
    The Ultimate Sender: Encodes concepts with RNN state and attention.

    Upgrades from basic version:
    - LSTM for maintaining internal state
    - Noise injection for robustness
    - Multi-head attention for signal refinement
    """

    def __init__(self, vocab_size=10, embed_dim=8, hidden_dim=16, noise_std=0.05):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.noise_std = noise_std

        # Core embedding layer
        self.embed = nn.Embedding(vocab_size, embed_dim)

        # LSTM for state maintenance
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

        # Projection to signal space
        self.signal_proj = nn.Linear(hidden_dim, embed_dim)

        # Attention mechanism for signal refinement
        self.attention = nn.MultiheadAttention(embed_dim, num_heads=2, batch_first=True)

        # Hidden state (maintained across calls)
        self.hidden_state = None
        self.cell_state = None

    def forward(self, concept, add_noise=True):
        """
        Forward pass: Concept ID -> 8D Signal Vector

        Args:
            concept: Tensor of shape [batch] or scalar
            add_noise: Whether to inject noise for robustness

        Returns:
            signal: Tensor of shape [batch, embed_dim] bounded to [-1, 1]
        """
        # Ensure batch dimension
        if not isinstance(concept, torch.Tensor):
            concept = torch.tensor([concept])
        elif concept.dim() == 0:
            concept = concept.unsqueeze(0)

        batch_size = concept.size(0)

        # Embedding lookup
        embedded = self.embed(concept)  # [batch, embed_dim]
        embedded = embedded.unsqueeze(1)  # [batch, 1, embed_dim] for LSTM

        # Initialize hidden state if needed
        if self.hidden_state is None or self.hidden_state.size(1) != batch_size:
            self.hidden_state = torch.zeros(1, batch_size, self.hidden_dim)
            self.cell_state = torch.zeros(1, batch_size, self.hidden_dim)

        # LSTM processing
        lstm_out, (self.hidden_state, self.cell_state) = self.lstm(
            embedded, (self.hidden_state, self.cell_state)
        )
        lstm_out = lstm_out.squeeze(1)  # [batch, hidden_dim]

        # Project to signal space
        signal = self.signal_proj(lstm_out)  # [batch, embed_dim]

        # Apply attention (self-attention over the signal components)
        signal_seq = signal.unsqueeze(1)  # [batch, 1, embed_dim]
        attended_signal, _ = self.attention(signal_seq, signal_seq, signal_seq)
        signal = attended_signal.squeeze(1)  # [batch, embed_dim]

        # Add noise for robustness (training only)
        if add_noise and self.training:
            noise = torch.randn_like(signal) * self.noise_std
            signal = signal + noise

        # Bound with tanh
        signal = torch.tanh(signal)

        return signal

    def reset_state(self):
        """Reset LSTM hidden state (for new conversation)"""
        self.hidden_state = None
        self.cell_state = None


class Receiver(nn.Module):
    """
    The Ultimate Receiver: Decodes signals with attention mechanism.

    Upgrades from basic version:
    - Attention to focus on high-priority signal dimensions
    - Deeper architecture for better representation
    - Temperature-controlled softmax for exploration
    """

    def __init__(self, embed_dim=8, vocab_size=10, hidden_dim=16, temperature=1.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.temperature = temperature

        # Attention mechanism to focus on signal components
        self.attention = nn.MultiheadAttention(embed_dim, num_heads=2, batch_first=True)

        # Deeper decoder architecture
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, signal, return_probs=False):
        """
        Forward pass: 8D Signal -> Concept ID

        Args:
            signal: Tensor of shape [batch, embed_dim]
            return_probs: If True, also return probability distribution

        Returns:
            concept: Predicted concept ID
            probs: (optional) Probability distribution over vocab
        """
        # Ensure batch dimension
        if signal.dim() == 1:
            signal = signal.unsqueeze(0)

        # Apply attention to focus on important dimensions
        signal_seq = signal.unsqueeze(1)  # [batch, 1, embed_dim]
        attended_signal, attention_weights = self.attention(
            signal_seq, signal_seq, signal_seq
        )
        signal = attended_signal.squeeze(1)  # [batch, embed_dim]

        # Decode to logits
        logits = self.decoder(signal)  # [batch, vocab_size]

        # Apply temperature scaling
        logits = logits / self.temperature

        # Softmax to probabilities
        probs = F.softmax(logits, dim=-1)

        # Argmax for concept prediction
        concept = torch.argmax(probs, dim=-1)

        if return_probs:
            return concept, probs
        return concept


class Mediator(nn.Module):
    """
    The Ultimate Mediator: Adversarial discriminator for signal validation.

    Upgrades from basic version:
    - Trained as a discriminator (GAN-style)
    - Actively searches for inconsistencies
    - Each mediator has unique "worldview" transformation
    """

    def __init__(self, embed_dim=8, hidden_dim=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        # Unique worldview transformation
        self.worldview = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, embed_dim)
        )

        # Discriminator network (like in GAN)
        self.discriminator = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),  # Concat original + transformed
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Output probability of being "valid"
        )

    def forward(self, signal):
        """
        Forward pass: Signal -> Validity Score

        Args:
            signal: Tensor of shape [batch, embed_dim]

        Returns:
            validity: Probability that signal is valid (0-1)
        """
        # Ensure batch dimension
        if signal.dim() == 1:
            signal = signal.unsqueeze(0)

        # Transform through unique worldview
        transformed = self.worldview(signal)

        # Concatenate original and transformed
        combined = torch.cat([signal, transformed], dim=-1)

        # Discriminate
        validity = self.discriminator(combined)

        return validity.squeeze(-1)

    def vote(self, signal, threshold=0.5):
        """
        Binary vote: Approve or Reject

        Args:
            signal: Tensor of shape [batch, embed_dim]
            threshold: Validity threshold for approval

        Returns:
            vote: Boolean (True = Approve, False = Reject)
        """
        validity = self.forward(signal)

        # Vote based on threshold
        vote = validity > threshold

        return vote.item() if vote.dim() == 0 else vote


class MediatorConsensus(nn.Module):
    """
    The Supreme Court: Manages multiple mediators for consensus.

    Enforces 66% consensus threshold strictly.
    """

    def __init__(self, num_mediators=3, embed_dim=8, hidden_dim=16, consensus_threshold=0.66):
        super().__init__()
        self.num_mediators = num_mediators
        self.consensus_threshold = consensus_threshold

        # Create multiple independent mediators
        self.mediators = nn.ModuleList([
            Mediator(embed_dim, hidden_dim) for _ in range(num_mediators)
        ])

    def forward(self, signal):
        """
        Get consensus decision from all mediators

        Args:
            signal: Tensor of shape [batch, embed_dim]

        Returns:
            approved: Boolean (True if consensus reached)
            votes: List of individual votes
            vote_count: Number of approvals
        """
        votes = []

        # Collect votes from all mediators
        for mediator in self.mediators:
            vote = mediator.vote(signal)
            votes.append(vote)

        # Count approvals
        vote_count = sum(votes)
        approval_rate = vote_count / self.num_mediators

        # Check consensus threshold
        approved = approval_rate >= self.consensus_threshold

        return approved, votes, vote_count


class PositionalEncoding(nn.Module):
    """
    Positional encoding for Transformer-based models.
    (Optional upgrade for future versions)
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape [batch, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1)]
        return x


def count_parameters(model):
    """Count trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the models
    print("=" * 60)
    print("CIVILIZATIONAGI - Neural Architecture Test")
    print("=" * 60)

    vocab_size = 10
    embed_dim = 8
    hidden_dim = 16

    # Initialize models
    sender = Sender(vocab_size, embed_dim, hidden_dim)
    receiver = Receiver(embed_dim, vocab_size, hidden_dim)
    consensus = MediatorConsensus(num_mediators=3, embed_dim=embed_dim, hidden_dim=hidden_dim)

    print(f"\nSender Parameters: {count_parameters(sender):,}")
    print(f"Receiver Parameters: {count_parameters(receiver):,}")
    print(f"Mediator Consensus Parameters: {count_parameters(consensus):,}")
    print(f"Total Parameters: {count_parameters(sender) + count_parameters(receiver) + count_parameters(consensus):,}")

    # Test forward pass
    print("\n" + "=" * 60)
    print("Testing Forward Pass")
    print("=" * 60)

    concept = torch.tensor(0)  # "peace"
    print(f"\nSender Concept: {concept.item()} (peace)")

    signal = sender(concept)
    print(f"Signal Shape: {signal.shape}")
    print(f"Signal: {signal.squeeze().detach().numpy()}")

    pred_concept, probs = receiver(signal, return_probs=True)
    print(f"\nReceiver Prediction: {pred_concept.item()}")
    print(f"Probabilities: {probs.squeeze().detach().numpy()}")

    approved, votes, vote_count = consensus(signal)
    print(f"\nMediator Votes: {votes}")
    print(f"Vote Count: {vote_count}/{consensus.num_mediators}")
    print(f"Approved: {approved}")

    print("\n" + "=" * 60)
    print("Architecture test complete!")
    print("=" * 60)
