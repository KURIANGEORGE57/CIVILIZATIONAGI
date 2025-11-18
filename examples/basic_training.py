#!/usr/bin/env python3
"""
Basic Training Example
======================

This example demonstrates how to train the CIVILIZATIONAGI system
and visualize the results.
"""

import sys
sys.path.insert(0, '..')

from src.environment import GridworldEnv
from src.training import CivilizationTrainer
from src.dashboard import CivilizationDashboard
import matplotlib.pyplot as plt


def main():
    print("=" * 70)
    print("CIVILIZATIONAGI - Basic Training Example")
    print("=" * 70)

    # Step 1: Create the environment
    print("\n1. Creating environment...")
    env = GridworldEnv(
        vocab_size=10,
        embed_dim=8,
        hidden_dim=16,
        num_senders=5,
        num_receivers=5,
        num_mediators=3
    )
    print(f"   ✓ Environment created with {env.num_senders} senders, "
          f"{env.num_receivers} receivers, {env.num_mediators} mediators")

    # Step 2: Show vocabulary
    print("\n2. Civilization Vocabulary:")
    for concept_id, word in env.vocab.items():
        cluster = env.get_cluster(concept_id)
        print(f"   {concept_id}: {word:12s} [{cluster}]")

    # Step 3: Create trainer
    print("\n3. Creating trainer...")
    trainer = CivilizationTrainer(
        environment=env,
        learning_rate=0.001,
        lambda_mediator=0.5
    )
    print(f"   ✓ Trainer initialized (LR: {trainer.learning_rate}, λ: {trainer.lambda_mediator})")

    # Step 4: Train the system
    print("\n4. Training the system...")
    print("   This will take a moment...")
    history = trainer.train(
        num_epochs=20,
        steps_per_epoch=50,
        verbose=False
    )
    print(f"   ✓ Training complete! {len(history['epoch'])} epochs")

    # Step 5: Show final metrics
    print("\n5. Final Metrics:")
    final_consensus = history["consensus_rate"][-1]
    final_understanding = history["understanding_rate"][-1]
    final_loss = history["total_loss"][-1]

    print(f"   Consensus Rate:     {final_consensus:.1%}")
    print(f"   Understanding Rate: {final_understanding:.1%}")
    print(f"   Total Loss:         {final_loss:.4f}")

    # Step 6: Evaluate
    print("\n6. Evaluating trained model...")
    metrics = trainer.evaluate(num_steps=100)
    print(f"   Evaluation Consensus:     {metrics['consensus_rate']:.1%}")
    print(f"   Evaluation Understanding: {metrics['understanding_rate']:.1%}")

    # Step 7: Create visualization
    print("\n7. Creating visualization...")
    dashboard = CivilizationDashboard(env.vocab)
    fig = dashboard.create_static_dashboard(history, metrics)

    # Save figure
    output_path = "training_results.png"
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"   ✓ Dashboard saved to: {output_path}")

    # Show figure
    print("\n8. Displaying dashboard...")
    print("   Close the window to exit.")
    plt.show()

    print("\n" + "=" * 70)
    print("Example complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
