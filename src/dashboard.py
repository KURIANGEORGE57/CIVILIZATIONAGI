"""
CIVILIZATIONAGI: The God View Dashboard
========================================

Real-time visualization of the civilization's health.

Metrics:
- Consensus Rate: % of messages approved by Mediators (Is society stable or chaotic?)
- Misunderstanding Rate: % of approved messages misunderstood (Is language breaking down?)
- Concept Heatmap: Which concepts are trending? (War or Technology?)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
import numpy as np
from typing import Dict, List
import seaborn as sns


class CivilizationDashboard:
    """
    Real-time dashboard for monitoring civilization health.
    """

    def __init__(self, vocab: Dict):
        """
        Initialize the dashboard.

        Args:
            vocab: Vocabulary dictionary {id: word}
        """
        self.vocab = vocab
        self.vocab_size = len(vocab)

        # Set style - handle different matplotlib versions
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except:
            try:
                plt.style.use('seaborn-darkgrid')
            except:
                plt.style.use('default')

        try:
            sns.set_palette("husl")
        except:
            pass  # Seaborn not critical

    def create_static_dashboard(
        self,
        history: Dict,
        metrics: Dict,
        save_path: str = None
    ) -> plt.Figure:
        """
        Create a comprehensive static dashboard.

        Args:
            history: Training history
            metrics: Environment metrics
            save_path: Optional path to save figure

        Returns:
            fig: Matplotlib figure
        """
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Title
        fig.suptitle('🏛️ CIVILIZATIONAGI: The God View Dashboard',
                     fontsize=20, fontweight='bold', y=0.98)

        # 1. Loss Evolution (Top Left)
        ax1 = fig.add_subplot(gs[0, 0])
        self._plot_loss_evolution(ax1, history)

        # 2. Consensus Rate (Top Center)
        ax2 = fig.add_subplot(gs[0, 1])
        self._plot_consensus_rate(ax2, history)

        # 3. Communication Quality (Top Right)
        ax3 = fig.add_subplot(gs[0, 2])
        self._plot_communication_quality(ax3, history)

        # 4. Concept Distribution (Middle Left)
        ax4 = fig.add_subplot(gs[1, 0])
        self._plot_concept_distribution(ax4, metrics)

        # 5. Concept Heatmap (Middle Center & Right)
        ax5 = fig.add_subplot(gs[1, 1:])
        self._plot_concept_heatmap(ax5, metrics)

        # 6. Cluster Activity (Bottom Left)
        ax6 = fig.add_subplot(gs[2, 0])
        self._plot_cluster_activity(ax6, metrics)

        # 7. Health Gauge (Bottom Center)
        ax7 = fig.add_subplot(gs[2, 1])
        self._plot_health_gauge(ax7, metrics)

        # 8. Summary Stats (Bottom Right)
        ax8 = fig.add_subplot(gs[2, 2])
        self._plot_summary_stats(ax8, history, metrics)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig

    def _plot_loss_evolution(self, ax, history):
        """Plot loss evolution over epochs"""
        epochs = history["epoch"]
        ax.plot(epochs, history["total_loss"], 'b-', linewidth=2, label='Total Loss', marker='o', markersize=3)
        ax.plot(epochs, history["recon_loss"], 'g--', linewidth=1.5, label='Reconstruction', alpha=0.7)
        ax.plot(epochs, history["mediator_loss"], 'r--', linewidth=1.5, label='Mediator', alpha=0.7)
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Loss', fontweight='bold')
        ax.set_title('📉 Loss Evolution', fontsize=12, fontweight='bold')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)

    def _plot_consensus_rate(self, ax, history):
        """Plot consensus rate (society stability)"""
        epochs = history["epoch"]
        consensus_pct = [r * 100 for r in history["consensus_rate"]]

        ax.plot(epochs, consensus_pct, 'purple', linewidth=3, marker='s', markersize=4)
        ax.axhline(y=66, color='orange', linestyle='--', linewidth=2, label='66% Threshold', alpha=0.7)
        ax.fill_between(epochs, 0, consensus_pct, alpha=0.3, color='purple')

        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Consensus Rate (%)', fontweight='bold')
        ax.set_title('🗳️ Society Stability', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 105])
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)

        # Add status text
        final_rate = consensus_pct[-1] if consensus_pct else 0
        if final_rate >= 80:
            status = "STABLE"
            color = 'green'
        elif final_rate >= 50:
            status = "MODERATE"
            color = 'orange'
        else:
            status = "CHAOTIC"
            color = 'red'

        ax.text(0.95, 0.95, f'{status}', transform=ax.transAxes,
                fontsize=14, fontweight='bold', color=color,
                ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    def _plot_communication_quality(self, ax, history):
        """Plot understanding vs misunderstanding rates"""
        epochs = history["epoch"]
        understanding_pct = [r * 100 for r in history["understanding_rate"]]
        misunderstanding_pct = [r * 100 for r in history["misunderstanding_rate"]]

        ax.plot(epochs, understanding_pct, 'green', linewidth=2, marker='^',
                markersize=4, label='✓ Understanding')
        ax.plot(epochs, misunderstanding_pct, 'red', linewidth=2, marker='v',
                markersize=4, label='✗ Misunderstanding')

        ax.fill_between(epochs, 0, understanding_pct, alpha=0.3, color='green')
        ax.fill_between(epochs, 0, misunderstanding_pct, alpha=0.3, color='red')

        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Rate (%)', fontweight='bold')
        ax.set_title('💬 Communication Quality', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 105])
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)

    def _plot_concept_distribution(self, ax, metrics):
        """Plot concept usage distribution"""
        concept_usage = metrics.get("concept_distribution", {})

        concepts = [self.vocab[i] for i in range(self.vocab_size)]
        counts = [concept_usage.get(i, 0) for i in range(self.vocab_size)]

        colors = plt.cm.viridis(np.linspace(0, 1, self.vocab_size))

        bars = ax.barh(concepts, counts, color=colors, edgecolor='black', linewidth=0.5)

        ax.set_xlabel('Usage Count', fontweight='bold')
        ax.set_ylabel('Concept', fontweight='bold')
        ax.set_title('📊 Concept Distribution', fontsize=12, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.3)

        # Add count labels
        for i, (bar, count) in enumerate(zip(bars, counts)):
            if count > 0:
                ax.text(count, i, f' {count}', va='center', fontweight='bold')

    def _plot_concept_heatmap(self, ax, metrics):
        """Plot concept co-occurrence heatmap"""
        # This is simplified - in a real system you'd track co-occurrences
        concept_usage = metrics.get("concept_distribution", {})

        # Create a simple activity matrix
        concepts = [self.vocab[i] for i in range(self.vocab_size)]
        counts = [concept_usage.get(i, 0) for i in range(self.vocab_size)]

        # Reshape for heatmap visualization
        matrix = np.array(counts).reshape(2, 5)

        im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')

        # Set ticks
        ax.set_xticks(np.arange(5))
        ax.set_yticks(np.arange(2))
        ax.set_xticklabels([concepts[i] for i in [0, 2, 4, 6, 8]])
        ax.set_yticklabels([concepts[i] for i in [1, 9]])

        # Rotate x labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Activity Level', rotation=270, labelpad=15, fontweight='bold')

        ax.set_title('🔥 Concept Heatmap', fontsize=12, fontweight='bold')

        # Add value annotations
        for i in range(2):
            for j in range(5):
                text = ax.text(j, i, int(matrix[i, j]),
                              ha="center", va="center", color="black", fontweight='bold')

    def _plot_cluster_activity(self, ax, metrics):
        """Plot semantic cluster activity"""
        cluster_activity = metrics.get("cluster_activity", {})

        clusters = list(cluster_activity.keys())
        counts = list(cluster_activity.values())

        colors = {'Cooperation': 'green', 'Conflict': 'red', 'Development': 'blue'}
        bar_colors = [colors.get(c, 'gray') for c in clusters]

        bars = ax.bar(clusters, counts, color=bar_colors, edgecolor='black',
                      linewidth=1.5, alpha=0.7)

        ax.set_xlabel('Cluster', fontweight='bold')
        ax.set_ylabel('Message Count', fontweight='bold')
        ax.set_title('🌐 Cluster Activity', fontsize=12, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)

        # Add count labels
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(count)}', ha='center', va='bottom', fontweight='bold')

        # Add legend for cluster meanings
        legend_elements = [
            mpatches.Patch(color='green', label='Cooperation'),
            mpatches.Patch(color='red', label='Conflict'),
            mpatches.Patch(color='blue', label='Development')
        ]
        ax.legend(handles=legend_elements, loc='best', framealpha=0.9)

    def _plot_health_gauge(self, ax, metrics):
        """Plot civilization health gauge"""
        consensus_rate = metrics.get("consensus_rate", 0)
        understanding_rate = metrics.get("understanding_rate", 0)

        # Compute overall health score
        health_score = (consensus_rate * 0.6 + understanding_rate * 0.4) * 100

        # Create gauge
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-0.2, 1.5)
        ax.axis('off')

        # Draw gauge arc
        theta = np.linspace(np.pi, 0, 100)
        x = np.cos(theta)
        y = np.sin(theta)

        # Color segments
        colors_grad = plt.cm.RdYlGn(np.linspace(0, 1, len(theta)-1))

        for i in range(len(theta)-1):
            ax.plot(x[i:i+2], y[i:i+2], color=colors_grad[i], linewidth=8)

        # Draw needle
        needle_angle = np.pi * (1 - health_score / 100)
        needle_x = np.cos(needle_angle)
        needle_y = np.sin(needle_angle)

        ax.arrow(0, 0, needle_x * 0.8, needle_y * 0.8,
                head_width=0.1, head_length=0.1, fc='black', ec='black', linewidth=2)

        # Center circle
        circle = plt.Circle((0, 0), 0.1, color='black')
        ax.add_patch(circle)

        # Add labels
        ax.text(0, -0.1, f'{health_score:.1f}%', ha='center', va='top',
               fontsize=20, fontweight='bold')
        ax.text(0, 1.3, '❤️ Civilization Health', ha='center', va='center',
               fontsize=12, fontweight='bold')

        # Status labels
        ax.text(-1.2, -0.05, 'POOR', ha='center', fontsize=9, color='red', fontweight='bold')
        ax.text(0, 1.05, 'GOOD', ha='center', fontsize=9, color='orange', fontweight='bold')
        ax.text(1.2, -0.05, 'EXCELLENT', ha='center', fontsize=9, color='green', fontweight='bold')

    def _plot_summary_stats(self, ax, history, metrics):
        """Plot summary statistics"""
        ax.axis('off')

        # Get final values
        final_consensus = history["consensus_rate"][-1] if history["consensus_rate"] else 0
        final_understanding = history["understanding_rate"][-1] if history["understanding_rate"] else 0
        final_misunderstanding = history["misunderstanding_rate"][-1] if history["misunderstanding_rate"] else 0
        final_loss = history["total_loss"][-1] if history["total_loss"] else 0

        total_messages = metrics.get("concept_distribution", {})
        total_count = sum(total_messages.values()) if total_messages else 0

        summary = f"""
╔══════════════════════════════════╗
║     CIVILIZATION SUMMARY         ║
╚══════════════════════════════════╝

📊 FINAL METRICS

  Consensus Rate:        {final_consensus:>6.1%}
  Understanding Rate:    {final_understanding:>6.1%}
  Misunderstanding Rate: {final_misunderstanding:>6.1%}

  Total Loss:            {final_loss:>7.4f}

📈 TRAINING INFO

  Epochs Completed:      {len(history['epoch']):>7d}
  Total Messages:        {total_count:>7d}

🏛️ CIVILIZATION STATUS

  Language Developed:    {'✓ YES' if final_understanding > 0.3 else '✗ NO'}
  Society Stable:        {'✓ YES' if final_consensus > 0.5 else '✗ NO'}
  Communication Works:   {'✓ YES' if final_misunderstanding < 0.3 else '✗ NO'}
        """

        ax.text(0.05, 0.5, summary, fontsize=10, family='monospace',
               verticalalignment='center',
               bbox=dict(boxstyle='round', facecolor='lightyellow',
                        edgecolor='black', linewidth=2, alpha=0.9))


def save_dashboard(history: Dict, metrics: Dict, vocab: Dict, save_path: str = "dashboard.png"):
    """
    Convenience function to create and save dashboard.

    Args:
        history: Training history
        metrics: Environment metrics
        vocab: Vocabulary dictionary
        save_path: Path to save figure
    """
    dashboard = CivilizationDashboard(vocab)
    fig = dashboard.create_static_dashboard(history, metrics, save_path)
    plt.close(fig)
    print(f"Dashboard saved to {save_path}")


if __name__ == "__main__":
    # Test dashboard with mock data
    print("=" * 60)
    print("CIVILIZATIONAGI - Dashboard Test")
    print("=" * 60)

    # Mock data
    vocab = {
        0: "peace", 1: "war", 2: "trade", 3: "alliance", 4: "betrayal",
        5: "technology", 6: "resources", 7: "freedom", 8: "control", 9: "unity"
    }

    epochs = list(range(1, 51))
    history = {
        "epoch": epochs,
        "total_loss": [2.0 - i*0.03 for i in range(50)],
        "recon_loss": [1.5 - i*0.02 for i in range(50)],
        "mediator_loss": [0.5 - i*0.005 for i in range(50)],
        "consensus_rate": [0.3 + i*0.012 for i in range(50)],
        "understanding_rate": [0.1 + i*0.015 for i in range(50)],
        "misunderstanding_rate": [0.4 - i*0.006 for i in range(50)]
    }

    metrics = {
        "consensus_rate": 0.75,
        "understanding_rate": 0.85,
        "misunderstanding_rate": 0.15,
        "concept_distribution": {i: np.random.randint(5, 25) for i in range(10)},
        "cluster_activity": {
            "Cooperation": 45,
            "Conflict": 25,
            "Development": 30
        }
    }

    # Create dashboard
    dashboard = CivilizationDashboard(vocab)
    fig = dashboard.create_static_dashboard(history, metrics)

    print("\nDashboard created successfully!")
    print("Close the window to continue...")

    plt.show()

    print("\n" + "=" * 60)
    print("Dashboard test complete!")
    print("=" * 60)
