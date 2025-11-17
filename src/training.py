"""
CIVILIZATIONAGI: The Master Algorithm
======================================

The Training Loop: The Algorithmic Heartbeat of the Ultimate System

Step 1: The Proposal (Forward Pass)
Step 2: The Judgment (Consensus Pass)
Step 3: The Understanding (Decoding Pass)
Step 4: The Learning (Backward Pass)

Loss = L_recon(Concept_send, Concept_recv) + λ * L_mediator
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm
import time


class CivilizationTrainer:
    """
    The Master Training Algorithm for the Emergent Consensus System.

    This class implements the complete training cycle that makes agents
    learn to communicate effectively through consensus.
    """

    def __init__(
        self,
        environment,
        learning_rate=0.001,
        lambda_mediator=0.5,
        device='cpu'
    ):
        """
        Initialize the trainer.

        Args:
            environment: GridworldEnv instance
            learning_rate: Learning rate for optimizer
            lambda_mediator: Weight for mediator loss (default: 0.5)
            device: 'cpu' or 'cuda'
        """
        self.env = environment
        self.learning_rate = learning_rate
        self.lambda_mediator = lambda_mediator
        self.device = device

        # Get all trainable parameters
        self.parameters = self.env.get_all_parameters()

        # Initialize optimizer (Adam is robust)
        self.optimizer = optim.Adam(self.parameters, lr=learning_rate)

        # Training history
        self.history = {
            "epoch": [],
            "total_loss": [],
            "recon_loss": [],
            "mediator_loss": [],
            "consensus_rate": [],
            "understanding_rate": [],
            "misunderstanding_rate": []
        }

    def compute_loss(
        self,
        sender_concept: torch.Tensor,
        signal: torch.Tensor,
        receiver_logits: torch.Tensor,
        mediator_approved: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the composite loss function.

        Loss = L_recon + λ * L_mediator

        Args:
            sender_concept: Original concept ID [batch]
            signal: Encoded signal [batch, embed_dim]
            receiver_logits: Receiver output logits [batch, vocab_size]
            mediator_approved: Whether mediators approved

        Returns:
            total_loss: Combined loss
            recon_loss: Reconstruction loss
            mediator_loss: Mediator penalty loss
        """
        # Reconstruction Loss: Cross-entropy between sent and received concepts
        recon_loss = F.cross_entropy(receiver_logits, sender_concept)

        # Mediator Loss: Penalty if message was rejected
        # The goal is to train senders to produce signals that mediators approve
        if not mediator_approved:
            # Strong penalty for rejection (forces sender to be clearer)
            mediator_loss = torch.tensor(1.0, device=self.device)
        else:
            # Small penalty even when approved (encourages improvement)
            mediator_loss = torch.tensor(0.1, device=self.device)

        # Total loss
        total_loss = recon_loss + self.lambda_mediator * mediator_loss

        return total_loss, recon_loss, mediator_loss

    def train_step(
        self,
        sender_idx: int = 0,
        receiver_idx: int = 0,
        concept_id: int = None
    ) -> Dict:
        """
        Execute one training step (The Life Cycle).

        Returns:
            step_info: Dictionary with loss and metrics
        """
        # Set to training mode
        self.env.senders[sender_idx].train()
        self.env.receivers[receiver_idx].train()
        self.env.mediator_consensus.train()

        # Step 1: The Proposal (Forward Pass)
        if concept_id is None:
            concept_id = np.random.randint(0, self.env.vocab_size)

        concept_tensor = torch.tensor([concept_id], device=self.device)
        sender = self.env.senders[sender_idx]
        receiver = self.env.receivers[receiver_idx]

        # Sender encodes
        signal = sender(concept_tensor)

        # Step 2: The Judgment (Consensus Pass)
        approved, votes, vote_count = self.env.mediator_consensus(signal)

        # Step 3: The Understanding (Decoding Pass)
        # Get receiver logits (before argmax) for loss computation
        signal_for_receiver = signal
        if signal.dim() == 1:
            signal_for_receiver = signal.unsqueeze(0)

        # Apply attention
        signal_seq = signal_for_receiver.unsqueeze(1)
        attended_signal, _ = receiver.attention(signal_seq, signal_seq, signal_seq)
        attended_signal = attended_signal.squeeze(1)

        # Decode
        logits = receiver.decoder(attended_signal)

        # Step 4: The Learning (Backward Pass)
        total_loss, recon_loss, mediator_loss = self.compute_loss(
            concept_tensor, signal, logits, approved
        )

        # Gradient descent
        self.optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.parameters, max_norm=1.0)

        self.optimizer.step()

        # Prepare step info
        pred_concept = torch.argmax(logits, dim=-1).item()
        understood = (pred_concept == concept_id)

        step_info = {
            "total_loss": total_loss.item(),
            "recon_loss": recon_loss.item(),
            "mediator_loss": mediator_loss.item(),
            "approved": approved,
            "understood": understood,
            "sender_concept": concept_id,
            "receiver_concept": pred_concept
        }

        return step_info

    def train_epoch(
        self,
        num_steps: int = 100,
        verbose: bool = True
    ) -> Dict:
        """
        Train for one epoch (multiple communication steps).

        Args:
            num_steps: Number of training steps per epoch
            verbose: Whether to show progress bar

        Returns:
            epoch_metrics: Aggregated metrics for the epoch
        """
        epoch_losses = []
        epoch_recon_losses = []
        epoch_mediator_losses = []
        approved_count = 0
        understood_count = 0

        # Reset environment stats
        self.env.reset_stats()

        # Training loop
        iterator = tqdm(range(num_steps), desc="Training") if verbose else range(num_steps)

        for step in iterator:
            # Random agent selection for diversity
            sender_idx = np.random.randint(0, self.env.num_senders)
            receiver_idx = np.random.randint(0, self.env.num_receivers)

            step_info = self.train_step(sender_idx, receiver_idx)

            epoch_losses.append(step_info["total_loss"])
            epoch_recon_losses.append(step_info["recon_loss"])
            epoch_mediator_losses.append(step_info["mediator_loss"])

            if step_info["approved"]:
                approved_count += 1
            if step_info["understood"]:
                understood_count += 1

            # Update progress bar
            if verbose and isinstance(iterator, tqdm):
                iterator.set_postfix({
                    "loss": f"{step_info['total_loss']:.3f}",
                    "consensus": f"{approved_count/(step+1):.1%}"
                })

        # Compute epoch metrics
        epoch_metrics = {
            "avg_loss": np.mean(epoch_losses),
            "avg_recon_loss": np.mean(epoch_recon_losses),
            "avg_mediator_loss": np.mean(epoch_mediator_losses),
            "consensus_rate": approved_count / num_steps,
            "understanding_rate": understood_count / num_steps,
            "misunderstanding_rate": (approved_count - understood_count) / num_steps if approved_count > 0 else 0.0
        }

        return epoch_metrics

    def train(
        self,
        num_epochs: int = 50,
        steps_per_epoch: int = 100,
        verbose: bool = True,
        checkpoint_interval: int = 10
    ) -> Dict:
        """
        Full training loop over multiple epochs.

        Args:
            num_epochs: Number of training epochs
            steps_per_epoch: Number of steps per epoch
            verbose: Whether to print progress
            checkpoint_interval: Save checkpoint every N epochs

        Returns:
            history: Training history
        """
        if verbose:
            print("=" * 60)
            print("CIVILIZATIONAGI - Master Training Algorithm")
            print("=" * 60)
            print(f"Epochs: {num_epochs}")
            print(f"Steps per epoch: {steps_per_epoch}")
            print(f"Learning rate: {self.learning_rate}")
            print(f"Lambda (mediator weight): {self.lambda_mediator}")
            print("=" * 60)

        start_time = time.time()

        for epoch in range(num_epochs):
            if verbose:
                print(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train one epoch
            epoch_metrics = self.train_epoch(steps_per_epoch, verbose=verbose)

            # Record history
            self.history["epoch"].append(epoch + 1)
            self.history["total_loss"].append(epoch_metrics["avg_loss"])
            self.history["recon_loss"].append(epoch_metrics["avg_recon_loss"])
            self.history["mediator_loss"].append(epoch_metrics["avg_mediator_loss"])
            self.history["consensus_rate"].append(epoch_metrics["consensus_rate"])
            self.history["understanding_rate"].append(epoch_metrics["understanding_rate"])
            self.history["misunderstanding_rate"].append(epoch_metrics["misunderstanding_rate"])

            # Print summary
            if verbose:
                print(f"  Loss: {epoch_metrics['avg_loss']:.4f} "
                      f"(Recon: {epoch_metrics['avg_recon_loss']:.4f}, "
                      f"Mediator: {epoch_metrics['avg_mediator_loss']:.4f})")
                print(f"  Consensus: {epoch_metrics['consensus_rate']:.1%}")
                print(f"  Understanding: {epoch_metrics['understanding_rate']:.1%}")
                print(f"  Misunderstanding: {epoch_metrics['misunderstanding_rate']:.1%}")

            # Save checkpoint
            if (epoch + 1) % checkpoint_interval == 0:
                checkpoint_path = f"checkpoint_epoch_{epoch+1}.pt"
                self.save_checkpoint(checkpoint_path)
                if verbose:
                    print(f"  Checkpoint saved: {checkpoint_path}")

        elapsed_time = time.time() - start_time

        if verbose:
            print("\n" + "=" * 60)
            print("Training Complete!")
            print("=" * 60)
            print(f"Time elapsed: {elapsed_time:.2f}s")
            print(f"Final consensus rate: {self.history['consensus_rate'][-1]:.1%}")
            print(f"Final understanding rate: {self.history['understanding_rate'][-1]:.1%}")
            print("=" * 60)

        return self.history

    def evaluate(self, num_steps: int = 100) -> Dict:
        """
        Evaluate the trained model.

        Args:
            num_steps: Number of evaluation steps

        Returns:
            metrics: Evaluation metrics
        """
        # Set to evaluation mode
        for sender in self.env.senders:
            sender.eval()
        for receiver in self.env.receivers:
            receiver.eval()
        self.env.mediator_consensus.eval()

        self.env.reset_stats()

        with torch.no_grad():
            for _ in range(num_steps):
                sender_idx = np.random.randint(0, self.env.num_senders)
                receiver_idx = np.random.randint(0, self.env.num_receivers)
                self.env.step(sender_idx=sender_idx, receiver_idx=receiver_idx)

        metrics = self.env.get_metrics()
        return metrics

    def save_checkpoint(self, path: str):
        """Save training checkpoint"""
        checkpoint = {
            "environment_state": {
                "senders": [s.state_dict() for s in self.env.senders],
                "receivers": [r.state_dict() for r in self.env.receivers],
                "mediators": self.env.mediator_consensus.state_dict()
            },
            "optimizer_state": self.optimizer.state_dict(),
            "history": self.history,
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "lambda_mediator": self.lambda_mediator
            }
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load training checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)

        # Restore model states
        for i, sender in enumerate(self.env.senders):
            sender.load_state_dict(checkpoint["environment_state"]["senders"][i])

        for i, receiver in enumerate(self.env.receivers):
            receiver.load_state_dict(checkpoint["environment_state"]["receivers"][i])

        self.env.mediator_consensus.load_state_dict(
            checkpoint["environment_state"]["mediators"]
        )

        # Restore optimizer state
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])

        # Restore history
        self.history = checkpoint["history"]


if __name__ == "__main__":
    from src.environment import GridworldEnv

    # Test the training algorithm
    print("=" * 60)
    print("CIVILIZATIONAGI - Training Algorithm Test")
    print("=" * 60)

    # Create environment
    env = GridworldEnv(
        vocab_size=10,
        embed_dim=8,
        hidden_dim=16,
        num_senders=3,
        num_receivers=3,
        num_mediators=3
    )

    # Create trainer
    trainer = CivilizationTrainer(
        environment=env,
        learning_rate=0.001,
        lambda_mediator=0.5
    )

    # Train for a few epochs
    history = trainer.train(
        num_epochs=5,
        steps_per_epoch=50,
        verbose=True
    )

    print("\n" + "=" * 60)
    print("Evaluating trained model...")
    print("=" * 60)

    metrics = trainer.evaluate(num_steps=100)
    print(f"Evaluation Metrics:")
    print(f"  Consensus Rate: {metrics['consensus_rate']:.1%}")
    print(f"  Understanding Rate: {metrics['understanding_rate']:.1%}")
    print(f"  Misunderstanding Rate: {metrics['misunderstanding_rate']:.1%}")

    print("\n" + "=" * 60)
    print("Training test complete!")
    print("=" * 60)
