"""
CIVILIZATIONAGI: FastAPI Server
================================

The Deployment Stack - Asynchronous Server for the Civilization System

Endpoints:
- POST /run - Run simulation with visualization
- POST /message - Send concept-level message
- POST /chat - Natural language conversation
- GET /metrics - Get civilization health metrics
- GET /health - Health check
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, List
import torch
import uvicorn
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from src.environment import GridworldEnv
from src.training import CivilizationTrainer
from src.narrative import NarrativeGenerator


# Pydantic models for request/response
class RunRequest(BaseModel):
    epochs: int = Field(default=50, ge=1, le=200, description="Number of training epochs")
    steps_per_epoch: int = Field(default=100, ge=10, le=500, description="Steps per epoch")
    learning_rate: float = Field(default=0.001, gt=0, lt=1, description="Learning rate")
    lambda_mediator: float = Field(default=0.5, ge=0, le=1, description="Mediator loss weight")


class MessageRequest(BaseModel):
    concept: Optional[int] = Field(default=None, ge=0, le=9, description="Concept ID (0-9) or random if None")
    sender_idx: int = Field(default=0, ge=0, description="Sender agent index")
    receiver_idx: int = Field(default=0, ge=0, description="Receiver agent index")


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, description="User message text")
    use_gpt2: bool = Field(default=False, description="Use GPT-2 for reply generation")


class RunResponse(BaseModel):
    status: str
    epochs_completed: int
    final_metrics: Dict
    visualization: str  # Base64 encoded image
    history: Dict


class MessageResponse(BaseModel):
    sender_concept: int
    sender_word: str
    receiver_concept: Optional[int]
    receiver_word: Optional[str]
    mediator_approved: bool
    vote_count: int
    understood: bool
    narrative: str


class ChatResponse(BaseModel):
    user_text: str
    sender_concept: str
    receiver_concept: Optional[str]
    reply_text: str
    mediator_approved: bool
    narrative: str


# Initialize FastAPI app
app = FastAPI(
    title="CIVILIZATIONAGI API",
    description="The Ultimate Emergent Consensus System - Multi-Agent Neural Communication",
    version="1.0.0"
)

# Global state
global_state = {
    "environment": None,
    "trainer": None,
    "narrator": None,
    "device": "cpu"
}


def initialize_system(device: str = "cpu"):
    """Initialize the CIVILIZATIONAGI system"""
    if global_state["environment"] is None:
        print("Initializing CIVILIZATIONAGI system...")

        # Create environment
        global_state["environment"] = GridworldEnv(
            vocab_size=10,
            embed_dim=8,
            hidden_dim=16,
            num_senders=5,
            num_receivers=5,
            num_mediators=3,
            device=device
        )

        # Create trainer
        global_state["trainer"] = CivilizationTrainer(
            environment=global_state["environment"],
            learning_rate=0.001,
            lambda_mediator=0.5,
            device=device
        )

        # Create narrative generator
        global_state["narrator"] = NarrativeGenerator(
            model_name="gpt2",
            device=device
        )

        print("System initialized successfully!")


@app.on_event("startup")
async def startup_event():
    """Initialize system on startup"""
    initialize_system(device=global_state["device"])


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "system_initialized": global_state["environment"] is not None
    }


@app.get("/metrics")
async def get_metrics():
    """Get current civilization health metrics (God View)"""
    if global_state["environment"] is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    metrics = global_state["environment"].get_metrics()

    return {
        "metrics": metrics,
        "vocabulary": global_state["environment"].vocab,
        "semantic_clusters": global_state["environment"].semantic_clusters
    }


@app.post("/run", response_model=RunResponse)
async def run_simulation(request: RunRequest):
    """
    Run a full training simulation with visualization.

    This is the main endpoint that executes the Master Algorithm.
    """
    if global_state["environment"] is None or global_state["trainer"] is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        # Update trainer hyperparameters
        global_state["trainer"].learning_rate = request.learning_rate
        global_state["trainer"].lambda_mediator = request.lambda_mediator
        global_state["trainer"].optimizer = torch.optim.Adam(
            global_state["trainer"].parameters,
            lr=request.learning_rate
        )

        # Reset history
        global_state["trainer"].history = {
            "epoch": [],
            "total_loss": [],
            "recon_loss": [],
            "mediator_loss": [],
            "consensus_rate": [],
            "understanding_rate": [],
            "misunderstanding_rate": []
        }

        # Train
        history = global_state["trainer"].train(
            num_epochs=request.epochs,
            steps_per_epoch=request.steps_per_epoch,
            verbose=False  # Don't print during API call
        )

        # Get final metrics
        metrics = global_state["environment"].get_metrics()

        # Generate visualization
        fig = create_training_visualization(history)
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)

        return RunResponse(
            status="success",
            epochs_completed=request.epochs,
            final_metrics=metrics,
            visualization=img_base64,
            history=history
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


@app.post("/message", response_model=MessageResponse)
async def send_message(request: MessageRequest):
    """
    Send a concept-level message through the system.

    Executes one communication cycle: Proposal -> Judgment -> Understanding
    """
    if global_state["environment"] is None or global_state["narrator"] is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        # Execute communication step
        result = global_state["environment"].step(
            concept_id=request.concept,
            sender_idx=request.sender_idx,
            receiver_idx=request.receiver_idx
        )

        # Generate narrative
        narrative = global_state["narrator"].generate_narrative(
            result,
            use_gpt2=False
        )

        return MessageResponse(
            sender_concept=result["sender_concept"],
            sender_word=result["sender_word"],
            receiver_concept=result["receiver_concept"],
            receiver_word=result["receiver_word"],
            mediator_approved=result["mediator_approved"],
            vote_count=result["vote_count"],
            understood=result["understood"],
            narrative=narrative
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Message failed: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Natural language chat interface.

    Extracts concept from user text, processes through the system,
    and generates a human-readable reply.
    """
    if global_state["environment"] is None or global_state["narrator"] is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        # Extract concept from user text
        concept_id = global_state["narrator"].extract_concept_from_text(
            request.text,
            global_state["environment"].vocab
        )

        if concept_id is None:
            # Random concept if none detected
            concept_id = np.random.randint(0, global_state["environment"].vocab_size)

        # Execute communication step
        result = global_state["environment"].step(concept_id=concept_id)

        # Generate narrative
        narrative = global_state["narrator"].generate_narrative(
            result,
            use_gpt2=request.use_gpt2
        )

        # Generate reply text
        receiver_word = result["receiver_word"] if result["receiver_word"] else "uncertainty"
        reply_text = global_state["narrator"].generate_reply(
            request.text,
            receiver_word,
            max_length=50
        )

        return ChatResponse(
            user_text=request.text,
            sender_concept=result["sender_word"],
            receiver_concept=result["receiver_word"],
            reply_text=reply_text,
            mediator_approved=result["mediator_approved"],
            narrative=narrative
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


def create_training_visualization(history: Dict) -> plt.Figure:
    """
    Create the "God View" Dashboard visualization.

    Shows:
    - Loss curves
    - Consensus rate
    - Understanding rate
    - Misunderstanding rate
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('CIVILIZATIONAGI: The God View Dashboard', fontsize=16, fontweight='bold')

    epochs = history["epoch"]

    # Plot 1: Loss curves
    ax1 = axes[0, 0]
    ax1.plot(epochs, history["total_loss"], 'b-', linewidth=2, label='Total Loss')
    ax1.plot(epochs, history["recon_loss"], 'g--', linewidth=1.5, label='Reconstruction Loss')
    ax1.plot(epochs, history["mediator_loss"], 'r--', linewidth=1.5, label='Mediator Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Consensus Rate (Is society stable or chaotic?)
    ax2 = axes[0, 1]
    ax2.plot(epochs, [r * 100 for r in history["consensus_rate"]], 'purple', linewidth=2)
    ax2.axhline(y=66, color='orange', linestyle='--', label='66% Threshold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Consensus Rate (%)')
    ax2.set_title('Consensus Rate: Society Stability')
    ax2.set_ylim([0, 105])
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Understanding Rate (Is language working?)
    ax3 = axes[1, 0]
    ax3.plot(epochs, [r * 100 for r in history["understanding_rate"]], 'green', linewidth=2, label='Understanding')
    ax3.plot(epochs, [r * 100 for r in history["misunderstanding_rate"]], 'red', linewidth=2, label='Misunderstanding')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Rate (%)')
    ax3.set_title('Communication Quality')
    ax3.set_ylim([0, 105])
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Final metrics summary
    ax4 = axes[1, 1]
    ax4.axis('off')

    final_metrics = f"""
    FINAL CIVILIZATION HEALTH

    Consensus Rate:        {history["consensus_rate"][-1]:.1%}
    Understanding Rate:    {history["understanding_rate"][-1]:.1%}
    Misunderstanding Rate: {history["misunderstanding_rate"][-1]:.1%}

    Total Loss:            {history["total_loss"][-1]:.4f}
    Reconstruction Loss:   {history["recon_loss"][-1]:.4f}
    Mediator Loss:         {history["mediator_loss"][-1]:.4f}

    Epochs Trained:        {len(epochs)}
    """

    ax4.text(0.1, 0.5, final_metrics, fontsize=12, family='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    return fig


def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the FastAPI server"""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    print("=" * 60)
    print("CIVILIZATIONAGI - FastAPI Server")
    print("=" * 60)
    print("Starting server on http://0.0.0.0:8000")
    print("API Documentation: http://0.0.0.0:8000/docs")
    print("=" * 60)

    run_server()
