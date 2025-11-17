#!/usr/bin/env python3
"""
CIVILIZATIONAGI: Main Entry Point
==================================

The Ultimate Emergent Consensus System - Command Line Interface

Usage:
    python main.py train --epochs 50
    python main.py chat
    python main.py server
    python main.py test
"""

import argparse
import sys
import torch
import matplotlib.pyplot as plt

from src.environment import GridworldEnv
from src.training import CivilizationTrainer
from src.narrative import NarrativeGenerator
from src.dashboard import CivilizationDashboard
from src.server import run_server


def print_banner():
    """Print the CIVILIZATIONAGI banner"""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║               🏛️  CIVILIZATIONAGI  🏛️                           ║
║                                                                  ║
║           The Ultimate Emergent Consensus System                ║
║                                                                  ║
║  A Simulation of Semiotic Evolution through Multi-Agent         ║
║  Neural Communication, Adversarial Consensus, and the           ║
║  Master Training Algorithm                                       ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝

Version: 1.0.0
Author: KURIANGEORGE57

"""
    print(banner)


def train_mode(args):
    """Training mode: Execute the Master Algorithm"""
    print("=" * 70)
    print("TRAINING MODE: The Master Algorithm")
    print("=" * 70)

    # Determine device
    device = 'cuda' if torch.cuda.is_available() and args.cuda else 'cpu'
    print(f"Device: {device}")

    # Create environment
    print("\nInitializing environment...")
    env = GridworldEnv(
        vocab_size=10,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_senders=args.num_senders,
        num_receivers=args.num_receivers,
        num_mediators=args.num_mediators,
        device=device
    )
    print(f"  Senders: {args.num_senders}")
    print(f"  Receivers: {args.num_receivers}")
    print(f"  Mediators: {args.num_mediators}")

    # Create trainer
    print("\nInitializing trainer...")
    trainer = CivilizationTrainer(
        environment=env,
        learning_rate=args.learning_rate,
        lambda_mediator=args.lambda_mediator,
        device=device
    )
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Lambda (mediator weight): {args.lambda_mediator}")

    # Train
    print("\n" + "=" * 70)
    print("Starting training...")
    print("=" * 70)

    history = trainer.train(
        num_epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        verbose=True,
        checkpoint_interval=args.checkpoint_interval
    )

    # Evaluate
    print("\n" + "=" * 70)
    print("Evaluating trained model...")
    print("=" * 70)

    metrics = trainer.evaluate(num_steps=args.eval_steps)
    print(f"Consensus Rate: {metrics['consensus_rate']:.1%}")
    print(f"Understanding Rate: {metrics['understanding_rate']:.1%}")
    print(f"Misunderstanding Rate: {metrics['misunderstanding_rate']:.1%}")

    # Generate dashboard
    if args.visualize:
        print("\n" + "=" * 70)
        print("Generating God View Dashboard...")
        print("=" * 70)

        dashboard = CivilizationDashboard(env.vocab)
        fig = dashboard.create_static_dashboard(history, metrics)

        if args.save_fig:
            plt.savefig(args.save_fig, dpi=150, bbox_inches='tight')
            print(f"Dashboard saved to: {args.save_fig}")

        if not args.no_display:
            plt.show()

        plt.close(fig)

    # Save checkpoint
    if args.save_checkpoint:
        trainer.save_checkpoint(args.save_checkpoint)
        print(f"\nCheckpoint saved to: {args.save_checkpoint}")

    print("\n" + "=" * 70)
    print("Training complete!")
    print("=" * 70)


def chat_mode(args):
    """Interactive chat mode"""
    print("=" * 70)
    print("CHAT MODE: Interactive Communication")
    print("=" * 70)

    # Determine device
    device = 'cuda' if torch.cuda.is_available() and args.cuda else 'cpu'
    print(f"Device: {device}")

    # Create environment
    print("\nInitializing environment...")
    env = GridworldEnv(
        vocab_size=10,
        embed_dim=8,
        hidden_dim=16,
        num_senders=3,
        num_receivers=3,
        num_mediators=3,
        device=device
    )

    # Create narrative generator
    print("Loading GPT-2 for narrative generation...")
    narrator = NarrativeGenerator(model_name="gpt2", device=device)

    print("\n" + "=" * 70)
    print("Chat Interface Ready!")
    print("=" * 70)
    print("\nCommands:")
    print("  Type a message to chat")
    print("  Type a concept name (peace, war, trade, etc.) to send directly")
    print("  Type 'vocab' to see vocabulary")
    print("  Type 'metrics' to see civilization health")
    print("  Type 'quit' to exit")
    print("\n" + "=" * 70)

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() == 'quit':
                print("Goodbye!")
                break

            if user_input.lower() == 'vocab':
                print("\nVocabulary (10 Pillars of Civilization):")
                for cid, word in env.vocab.items():
                    cluster = env.get_cluster(cid)
                    print(f"  {cid}: {word:12s} [{cluster}]")
                continue

            if user_input.lower() == 'metrics':
                metrics = env.get_metrics()
                print("\nCivilization Health Metrics:")
                print(f"  Consensus Rate: {metrics['consensus_rate']:.1%}")
                print(f"  Understanding Rate: {metrics['understanding_rate']:.1%}")
                print(f"  Misunderstanding Rate: {metrics['misunderstanding_rate']:.1%}")
                print(f"  Total Messages: {sum(metrics['concept_distribution'].values())}")
                continue

            # Extract concept from text
            concept_id = narrator.extract_concept_from_text(user_input, env.vocab)

            # Execute communication
            result = env.step(concept_id=concept_id)

            # Generate narrative
            narrative = narrator.generate_narrative(result, use_gpt2=False)

            # Display result
            print(f"\nSystem: {narrative}")
            print(f"  [Sent: {result['sender_word']} → Received: {result['receiver_word']}]")
            print(f"  [Approved: {result['mediator_approved']} | Understood: {result['understood']}]")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def server_mode(args):
    """Server mode: Run FastAPI server"""
    print("=" * 70)
    print("SERVER MODE: FastAPI REST API")
    print("=" * 70)

    print(f"\nStarting server on {args.host}:{args.port}")
    print(f"API Documentation: http://{args.host}:{args.port}/docs")
    print("\nEndpoints:")
    print("  POST /run      - Run training simulation")
    print("  POST /message  - Send concept message")
    print("  POST /chat     - Natural language chat")
    print("  GET  /metrics  - Get civilization metrics")
    print("  GET  /health   - Health check")
    print("\n" + "=" * 70)

    run_server(host=args.host, port=args.port)


def test_mode(args):
    """Test mode: Run all component tests"""
    print("=" * 70)
    print("TEST MODE: Component Validation")
    print("=" * 70)

    device = 'cuda' if torch.cuda.is_available() and args.cuda else 'cpu'

    # Test 1: Models
    print("\n1. Testing Neural Network Models...")
    from src.models import Sender, Receiver, MediatorConsensus

    sender = Sender(vocab_size=10, embed_dim=8, hidden_dim=16).to(device)
    receiver = Receiver(embed_dim=8, vocab_size=10, hidden_dim=16).to(device)
    consensus = MediatorConsensus(num_mediators=3, embed_dim=8, hidden_dim=16).to(device)

    concept = torch.tensor([0]).to(device)
    signal = sender(concept)
    pred_concept, probs = receiver(signal, return_probs=True)
    approved, votes, vote_count = consensus(signal)

    print(f"   ✓ Sender: {signal.shape}")
    print(f"   ✓ Receiver: {pred_concept.item()}")
    print(f"   ✓ Mediators: {vote_count}/3 approved")

    # Test 2: Environment
    print("\n2. Testing Environment...")
    env = GridworldEnv(
        vocab_size=10,
        embed_dim=8,
        hidden_dim=16,
        num_senders=3,
        num_receivers=3,
        num_mediators=3,
        device=device
    )

    result = env.step(concept_id=0)
    print(f"   ✓ Communication: {result['sender_word']} -> {result['receiver_word']}")
    print(f"   ✓ Approved: {result['mediator_approved']}")

    # Test 3: Training
    print("\n3. Testing Training Loop...")
    trainer = CivilizationTrainer(
        environment=env,
        learning_rate=0.001,
        lambda_mediator=0.5,
        device=device
    )

    step_info = trainer.train_step()
    print(f"   ✓ Loss: {step_info['total_loss']:.4f}")
    print(f"   ✓ Approved: {step_info['approved']}")

    # Test 4: Narrative Generator
    print("\n4. Testing Narrative Generator...")
    narrator = NarrativeGenerator(model_name="gpt2", device=device)

    narrative = narrator.generate_narrative(result, use_gpt2=False)
    print(f"   ✓ Narrative: {narrative[:50]}...")

    # Test 5: Dashboard
    print("\n5. Testing Dashboard...")
    dashboard = CivilizationDashboard(env.vocab)

    mock_history = {
        "epoch": [1, 2, 3],
        "total_loss": [2.0, 1.5, 1.0],
        "recon_loss": [1.5, 1.0, 0.5],
        "mediator_loss": [0.5, 0.5, 0.5],
        "consensus_rate": [0.3, 0.5, 0.7],
        "understanding_rate": [0.2, 0.4, 0.6],
        "misunderstanding_rate": [0.1, 0.1, 0.1]
    }

    metrics = env.get_metrics()
    fig = dashboard.create_static_dashboard(mock_history, metrics)
    plt.close(fig)
    print(f"   ✓ Dashboard created")

    print("\n" + "=" * 70)
    print("All tests passed! ✓")
    print("=" * 70)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="CIVILIZATIONAGI: The Ultimate Emergent Consensus System",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Subcommands
    subparsers = parser.add_subparsers(dest='mode', help='Operation mode')

    # Train mode
    train_parser = subparsers.add_parser('train', help='Training mode')
    train_parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    train_parser.add_argument('--steps-per-epoch', type=int, default=100, help='Steps per epoch')
    train_parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    train_parser.add_argument('--lambda-mediator', type=float, default=0.5, help='Mediator loss weight')
    train_parser.add_argument('--embed-dim', type=int, default=8, help='Embedding dimension')
    train_parser.add_argument('--hidden-dim', type=int, default=16, help='Hidden dimension')
    train_parser.add_argument('--num-senders', type=int, default=5, help='Number of senders')
    train_parser.add_argument('--num-receivers', type=int, default=5, help='Number of receivers')
    train_parser.add_argument('--num-mediators', type=int, default=3, help='Number of mediators')
    train_parser.add_argument('--checkpoint-interval', type=int, default=10, help='Checkpoint interval')
    train_parser.add_argument('--eval-steps', type=int, default=100, help='Evaluation steps')
    train_parser.add_argument('--visualize', action='store_true', help='Generate visualization')
    train_parser.add_argument('--save-fig', type=str, help='Save figure path')
    train_parser.add_argument('--save-checkpoint', type=str, help='Save checkpoint path')
    train_parser.add_argument('--no-display', action='store_true', help='Do not display plot')
    train_parser.add_argument('--cuda', action='store_true', help='Use CUDA if available')

    # Chat mode
    chat_parser = subparsers.add_parser('chat', help='Interactive chat mode')
    chat_parser.add_argument('--cuda', action='store_true', help='Use CUDA if available')

    # Server mode
    server_parser = subparsers.add_parser('server', help='Run FastAPI server')
    server_parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host')
    server_parser.add_argument('--port', type=int, default=8000, help='Server port')

    # Test mode
    test_parser = subparsers.add_parser('test', help='Run component tests')
    test_parser.add_argument('--cuda', action='store_true', help='Use CUDA if available')

    args = parser.parse_args()

    # Print banner
    print_banner()

    # Execute mode
    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'chat':
        chat_mode(args)
    elif args.mode == 'server':
        server_mode(args)
    elif args.mode == 'test':
        test_mode(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
