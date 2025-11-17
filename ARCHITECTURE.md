# CIVILIZATIONAGI Architecture

This document provides a comprehensive technical overview of the CIVILIZATIONAGI system architecture, neural network design, and communication protocols.

## Table of Contents

1. [System Overview](#system-overview)
2. [Neural Network Components](#neural-network-components)
3. [Communication Protocol](#communication-protocol)
4. [Mediator Consensus Mechanism](#mediator-consensus-mechanism)
5. [Concept Vocabulary System](#concept-vocabulary-system)
6. [Natural Language Integration](#natural-language-integration)
7. [Design Decisions](#design-decisions)
8. [Limitations & Future Work](#limitations--future-work)

---

## System Overview

CIVILIZATIONAGI implements a **multi-agent neural communication system** with three primary agent types:

```
┌─────────────────────────────────────────────────────────┐
│                    Communication Flow                    │
└─────────────────────────────────────────────────────────┘

    Concept ID (0-9)
         │
         ▼
    ┌──────────┐       Signal        ┌────────────┐
    │  SENDER  │──────(embedding)─────▶│  RECEIVER  │
    └──────────┘                       └────────────┘
         │                                   │
         │                                   │
         │           Signal + Reply          │
         └────────────────┬──────────────────┘
                          ▼
                 ┌─────────────────┐
                 │   MEDIATORS     │
                 │  (Vote: Yes/No) │
                 └─────────────────┘
                          │
                          ▼
                   Approval Decision
                  (Threshold: 66%)
```

### Key Properties

- **Discrete Vocabulary**: 10 civilization concepts (peace, war, trade, etc.)
- **Continuous Representation**: 8-dimensional embedding space
- **Multi-Agent Validation**: 3 independent mediator voters
- **Hybrid Communication**: Concept-level + Natural language modes

---

## Neural Network Components

### 1. Sender Network

**Purpose**: Encode discrete concepts into continuous neural embeddings

**Architecture**:
```python
class Sender(nn.Module):
    def __init__(self, vocab_size=10, embed_dim=8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)  # Lookup table
        self.lin = nn.Linear(embed_dim, embed_dim)        # Transformation

    def forward(self, concept):
        embedding = self.embed(concept)      # [batch, embed_dim]
        signal = torch.tanh(self.lin(embedding))  # Bounded output
        return signal
```

**Layer Breakdown**:
| Layer | Input | Output | Parameters |
|-------|-------|--------|------------|
| Embedding | Concept ID (int) | [8] vector | 10 × 8 = 80 |
| Linear | [8] | [8] | 8 × 8 + 8 = 72 |
| Tanh | [8] | [8] (bounded) | 0 |
| **Total** | | | **152 params** |

**Design Rationale**:
- **Embedding layer**: Provides learnable concept representations
- **Linear transformation**: Allows concepts to be projected into a communication space
- **Tanh activation**: Bounds signals to [-1, 1] for stability

---

### 2. Receiver Network

**Purpose**: Decode continuous signals back into discrete concepts

**Architecture**:
```python
class Receiver(nn.Module):
    def __init__(self, embed_dim=8, vocab_size=10):
        super().__init__()
        self.lin = nn.Linear(embed_dim, vocab_size)

    def forward(self, signal):
        logits = self.lin(signal)                    # [batch, vocab_size]
        probs = F.softmax(logits, dim=-1)           # Probability distribution
        concept = torch.argmax(probs)                # Most likely concept
        return concept
```

**Layer Breakdown**:
| Layer | Input | Output | Parameters |
|-------|-------|--------|------------|
| Linear | [8] | [10] | 8 × 10 + 10 = 90 |
| Softmax | [10] | [10] (probs) | 0 |
| Argmax | [10] | 1 (int) | 0 |
| **Total** | | | **90 params** |

**Design Rationale**:
- **Linear layer**: Maps embeddings to concept logits
- **Softmax**: Converts logits to valid probability distribution
- **Argmax**: Deterministic selection (no sampling) for reproducibility

---

### 3. Mediator Network

**Purpose**: Validate communication fidelity through similarity voting

**Architecture**:
```python
class Mediator(nn.Module):
    def __init__(self, embed_dim=8):
        super().__init__()
        self.lin = nn.Linear(embed_dim, embed_dim)

    def vote(self, signal, interpreted_concept):
        # Transform signal through learned projection
        transformed = self.lin(signal)

        # Compute similarity via dot product
        similarity = torch.dot(
            signal.flatten(),
            transformed.flatten()
        ).item()

        # Binary vote based on threshold
        return similarity > 0  # Approve if positive correlation
```

**Layer Breakdown**:
| Layer | Input | Output | Parameters |
|-------|-------|--------|------------|
| Linear | [8] | [8] | 8 × 8 + 8 = 72 |
| **Total** | | | **72 params/mediator** |

**Voting Mechanism**:
```
Similarity Score = signal · transformed_signal

Vote = {
    Yes (1)  if similarity > 0
    No (0)   if similarity ≤ 0
}
```

**Design Rationale**:
- Each mediator has its own learned transformation
- Similarity metric (dot product) measures signal coherence
- Binary voting simplifies consensus logic
- Multiple mediators provide robustness against individual errors

---

## Communication Protocol

### Protocol Flow

```
Step 1: Concept Selection
  ├─ User input OR random sampling
  └─ Concept ID ∈ {0, 1, ..., 9}

Step 2: Signal Encoding (Sender)
  ├─ Lookup embedding for concept
  ├─ Transform through linear layer
  └─ Output: signal ∈ ℝ^8, bounded to [-1, 1]

Step 3: Signal Decoding (Receiver)
  ├─ Project signal to concept logits
  ├─ Apply softmax normalization
  └─ Output: concept ID (argmax)

Step 4: Mediator Validation
  ├─ Each mediator votes (Yes/No)
  ├─ Count votes: approved = sum(votes)
  └─ Threshold check: approved > num_mediators / 2

Step 5: Response
  ├─ Return original + interpreted concepts
  ├─ Return approval status
  └─ (Optional) Generate natural language reply
```

### Message Format

**Concept Mode** (`/message` endpoint):
```json
{
  "original_concept": 0,
  "original_word": "peace",
  "reply_concept": 9,
  "reply_word": "unity",
  "mediator_approved": true
}
```

**Natural Language Mode** (`/chat` endpoint):
```json
{
  "user_text": "Let's discuss peace",
  "sender_concept": "peace",
  "receiver_concept": "unity",
  "reply_text": "I believe unity is essential for lasting peace.",
  "mediator_approved": true
}
```

---

## Mediator Consensus Mechanism

### Voting Algorithm

```python
def consensus_decision(mediators, signal, interpreted_concept):
    """
    Multi-agent voting system for message validation
    """
    votes = []

    # Each mediator casts independent vote
    for mediator in mediators:
        vote = mediator.vote(signal, interpreted_concept)
        votes.append(vote)

    # Count approvals
    approvals = sum(votes)
    total_mediators = len(votes)

    # Check consensus threshold (66%)
    approval_rate = approvals / total_mediators
    consensus_threshold = 0.66

    return approval_rate > consensus_threshold
```

### Consensus Properties

| Property | Value | Rationale |
|----------|-------|-----------|
| Number of Mediators | 3 | Allows meaningful majority (2/3) |
| Consensus Threshold | 66% (2 out of 3) | Requires super-majority |
| Voting Method | Binary (Yes/No) | Simple and interpretable |
| Vote Independence | Each mediator has own weights | Prevents correlated failures |

### Example Scenarios

```
Scenario A: Strong Consensus
  Mediator 1: Yes (similarity = 0.8)
  Mediator 2: Yes (similarity = 0.6)
  Mediator 3: Yes (similarity = 0.9)
  → Result: APPROVED (3/3 = 100%)

Scenario B: Weak Consensus
  Mediator 1: Yes (similarity = 0.3)
  Mediator 2: Yes (similarity = 0.1)
  Mediator 3: No (similarity = -0.2)
  → Result: APPROVED (2/3 = 66.7%)

Scenario C: Rejected
  Mediator 1: Yes (similarity = 0.4)
  Mediator 2: No (similarity = -0.1)
  Mediator 3: No (similarity = -0.5)
  → Result: REJECTED (1/3 = 33.3%)
```

---

## Concept Vocabulary System

### Vocabulary Design

The system uses a **fixed vocabulary of 10 concepts** representing fundamental aspects of civilization dynamics:

```python
VOCAB = {
    0: "peace",       # Absence of conflict
    1: "war",         # Active conflict
    2: "trade",       # Economic exchange
    3: "alliance",    # Cooperative partnership
    4: "betrayal",    # Trust violation
    5: "technology",  # Innovation/progress
    6: "resources",   # Material assets
    7: "freedom",     # Autonomy/liberty
    8: "control",     # Authority/power
    9: "unity"        # Cohesion/solidarity
}
```

### Concept Relationships (Semantic Structure)

```
Cooperation Cluster:
  ├─ peace (0)
  ├─ alliance (3)
  ├─ trade (2)
  └─ unity (9)

Conflict Cluster:
  ├─ war (1)
  ├─ betrayal (4)
  └─ control (8)

Resource Cluster:
  ├─ resources (6)
  ├─ technology (5)
  └─ trade (2)

Autonomy Cluster:
  ├─ freedom (7)
  ├─ control (8)
  └─ unity (9)
```

### Bidirectional Mapping

```python
# ID → Word
VOCAB = {0: "peace", 1: "war", ...}

# Word → ID
REVERSE_VOCAB = {"peace": 0, "war": 1, ...}

# Usage
concept_id = REVERSE_VOCAB["peace"]  # 0
word = VOCAB[concept_id]              # "peace"
```

---

## Natural Language Integration

### GPT-2 Pipeline

The system uses Hugging Face's GPT-2 for natural language understanding and generation:

```python
from transformers import pipeline

nlp_generator = pipeline(
    "text-generation",
    model="gpt2"  # 124M parameter model
)
```

### Text → Concept Mapping

**Simple keyword-based approach**:
```python
def extract_concept(user_text):
    """Map user text to concept ID via keyword matching"""
    user_text_lower = user_text.lower()

    for word, concept_id in REVERSE_VOCAB.items():
        if word in user_text_lower:
            return concept_id

    # Fallback: random concept
    return random.randint(0, 9)
```

**Example**:
- Input: "Let's discuss peace and trade"
- Match: "peace" → concept_id = 0
- Output: Sender encodes concept 0

### Concept → Text Generation

```python
def generate_reply(user_text, receiver_concept):
    """Generate natural language reply using GPT-2"""
    prompt = f"User: {user_text}\nAgent:"

    output = nlp_generator(
        prompt,
        max_length=30,
        num_return_sequences=1
    )

    reply = output[0]['generated_text'].split("Agent:")[1].strip()
    return reply
```

**Limitations**:
- No fine-tuning on civilization concepts
- No context from previous conversation turns
- Keyword matching is simplistic (could use embeddings)
- GPT-2 generation not conditioned on receiver concept

---

## Design Decisions

### 1. Why 8-Dimensional Embeddings?

**Choice**: `embed_dim = 8`

**Rationale**:
- Small enough for efficient computation
- Large enough to represent 10 concepts with margin
- Rule of thumb: `embed_dim ≈ vocab_size^0.25 × 4` → 10^0.25 × 4 ≈ 7.1
- Allows visualization in reduced dimensions (PCA/t-SNE)

### 2. Why Tanh Activation in Sender?

**Choice**: `torch.tanh(signal)`

**Rationale**:
- Bounds signals to [-1, 1] for stability
- Smooth gradients (unlike ReLU cutoffs)
- Symmetric around 0 (useful for similarity metrics)
- Traditional choice for recurrent networks (LSTM heritage)

### 3. Why Dot Product for Mediator Similarity?

**Choice**: `torch.dot(signal, transformed_signal)`

**Rationale**:
- Computationally efficient (O(n) vs O(n²) for full matrices)
- Interpretable (measures alignment/coherence)
- Scale-invariant when signals are normalized
- Common in attention mechanisms

### 4. Why 66% Consensus Threshold?

**Choice**: `consensus = 0.66` (2 out of 3 mediators)

**Rationale**:
- Super-majority prevents single rogue mediator from blocking
- Higher than simple majority (50%) for increased reliability
- Common in governance systems (e.g., constitutional amendments)
- With 3 mediators, requires exactly 2 votes (clear majority)

### 5. Why Fixed Vocabulary?

**Choice**: 10 hardcoded concepts

**Rationale**:
- Simplifies learning (closed-world assumption)
- Interpretable for humans
- Facilitates systematic evaluation
- Sufficient for proof-of-concept
- **Limitation**: Not extensible without retraining

---

## Limitations & Future Work

### Current Limitations

1. **No Training Loop**
   - Networks initialized randomly, never updated
   - No loss function or optimizer
   - Communication is random, not learned

2. **Shallow Architecture**
   - Single-layer networks (no depth)
   - Limited representational capacity
   - Could benefit from multi-layer perceptrons

3. **No Context**
   - Each message is independent
   - No conversation history
   - No memory mechanism (e.g., LSTM/Transformer)

4. **Simplistic NLP Integration**
   - Keyword matching for concept extraction
   - GPT-2 not conditioned on concepts
   - No semantic similarity (could use BERT embeddings)

5. **Hard-Coded Vocabulary**
   - Fixed to 10 concepts
   - Expanding requires code changes
   - No mechanism for learning new concepts

6. **No Adversarial Robustness**
   - Mediators could be fooled by crafted signals
   - No security guarantees
   - Vulnerable to Byzantine failures

### Future Improvements

#### Short-Term (Low Effort, High Impact)

- [ ] **Add Training Loop**: Implement sender-receiver game with reconstruction loss
  ```python
  loss = F.cross_entropy(receiver_logits, original_concept)
  ```

- [ ] **Conversation History**: Track context across multiple turns
  ```python
  context = {"history": [], "current_topic": None}
  ```

- [ ] **Semantic Concept Extraction**: Use BERT/sentence-transformers for keyword matching
  ```python
  from sentence_transformers import SentenceTransformer
  model = SentenceTransformer('all-MiniLM-L6-v2')
  ```

- [ ] **Configurable Vocabulary**: Load concepts from JSON/YAML file

#### Medium-Term (Moderate Effort)

- [ ] **Multi-Layer Networks**: Add depth for complex representations
- [ ] **Attention Mechanism**: Let receiver attend to signal components
- [ ] **Reinforcement Learning**: Use mediator feedback as reward signal
- [ ] **Conversation Fine-Tuning**: Train GPT-2 on civilization dialogue corpus
- [ ] **Embedding Visualization**: t-SNE/UMAP of learned concept space

#### Long-Term (Research Directions)

- [ ] **Emergent Language**: Study how communication protocols evolve
- [ ] **Multi-Agent Dialogue**: Extend to N senders + N receivers
- [ ] **Adversarial Training**: Robustify mediators against attacks
- [ ] **Theory of Mind**: Model other agents' beliefs/intentions
- [ ] **Cross-Lingual Transfer**: Map to multiple human languages

---

## References & Inspiration

1. **Emergent Communication**: Lazaridou & Baroni (2020) - "Emergent Multi-Agent Communication in the Deep Learning Era"
2. **Sender-Receiver Games**: Lewis (1969) - "Convention: A Philosophical Study"
3. **Neural Module Networks**: Andreas et al. (2016) - "Neural Module Networks"
4. **Consensus Mechanisms**: Lamport et al. (1982) - "Byzantine Generals Problem"

---

**Last Updated**: 2025-01-17
**Maintained By**: KURIANGEORGE57
