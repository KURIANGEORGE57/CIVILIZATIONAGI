#!/usr/bin/env python3
"""
Interactive Chat Example
========================

This example demonstrates the natural language chat interface.
"""

import sys
sys.path.insert(0, '..')

from src.environment import GridworldEnv
from src.narrative import NarrativeGenerator


def main():
    print("=" * 70)
    print("CIVILIZATIONAGI - Interactive Chat Example")
    print("=" * 70)

    # Initialize environment
    print("\nInitializing environment...")
    env = GridworldEnv(
        vocab_size=10,
        embed_dim=8,
        hidden_dim=16,
        num_senders=3,
        num_receivers=3,
        num_mediators=3
    )

    # Initialize narrative generator
    print("Loading GPT-2 for narrative generation...")
    narrator = NarrativeGenerator(model_name="gpt2", device="cpu")

    print("\n" + "=" * 70)
    print("Ready! Try these example messages:")
    print("  - 'I propose peace between our nations'")
    print("  - 'We should focus on trade and technology'")
    print("  - 'War is approaching'")
    print("  - Or just type concept names: peace, war, trade, etc.")
    print("\nType 'quit' to exit, 'stats' for statistics")
    print("=" * 70)

    # Chat loop
    message_count = 0
    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() == 'quit':
                break

            if user_input.lower() == 'stats':
                metrics = env.get_metrics()
                print("\n📊 Civilization Statistics:")
                print(f"  Total Messages:       {message_count}")
                print(f"  Consensus Rate:       {metrics['consensus_rate']:.1%}")
                print(f"  Understanding Rate:   {metrics['understanding_rate']:.1%}")
                print(f"  Misunderstanding Rate:{metrics['misunderstanding_rate']:.1%}")

                print("\n  Cluster Activity:")
                for cluster, count in metrics['cluster_activity'].items():
                    print(f"    {cluster:15s}: {count} messages")
                continue

            # Extract concept from user text
            concept_id = narrator.extract_concept_from_text(user_input, env.vocab)

            # Execute communication
            result = env.step(concept_id=concept_id)
            message_count += 1

            # Generate narrative
            narrative = narrator.generate_narrative(result, use_gpt2=False)

            # Display result
            print(f"\nSystem: {narrative}")

            # Show technical details
            print(f"\n  📡 Technical Details:")
            print(f"     Sent: {result['sender_word']} (ID: {result['sender_concept']})")
            print(f"     Received: {result['receiver_word']} (ID: {result['receiver_concept']})")
            print(f"     Mediator Votes: {result['vote_count']}/{len(result['mediator_votes'])}")
            print(f"     Approved: {'✓ Yes' if result['mediator_approved'] else '✗ No'}")
            print(f"     Understood: {'✓ Yes' if result['understood'] else '✗ No'}")

        except KeyboardInterrupt:
            print("\n\nInterrupted by user.")
            break
        except Exception as e:
            print(f"\nError: {e}")

    # Final statistics
    print("\n" + "=" * 70)
    print("Session Summary")
    print("=" * 70)
    metrics = env.get_metrics()
    print(f"Total Messages:       {message_count}")
    print(f"Final Consensus Rate: {metrics['consensus_rate']:.1%}")
    print(f"Final Understanding:  {metrics['understanding_rate']:.1%}")

    print("\nMost Used Concepts:")
    sorted_concepts = sorted(
        metrics['concept_distribution'].items(),
        key=lambda x: x[1],
        reverse=True
    )
    for concept_id, count in sorted_concepts[:5]:
        if count > 0:
            print(f"  {env.vocab[concept_id]:12s}: {count} times")

    print("\n" + "=" * 70)
    print("Goodbye!")
    print("=" * 70)


if __name__ == "__main__":
    main()
