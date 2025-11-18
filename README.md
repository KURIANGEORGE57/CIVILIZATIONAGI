# CIVILIZATIONAGI 🧠🌐

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

An experimental AI research sandbox exploring **emergent communication** between neural agents using civilization-themed concepts. Built with PyTorch and FastAPI, this project demonstrates how AI agents can learn to communicate about abstract ideas like peace, war, trade, and unity through a mediator-based consensus mechanism.

## 🎯 Overview

CIVILIZATIONAGI is a multi-agent neural communication system where:
- **Senders** encode abstract concepts into neural embeddings
- **Receivers** decode signals back into interpretable concepts
- **Mediators** validate and approve/reject communications through consensus voting
- **GPT-2** provides natural language understanding and generation

The system operates on a fixed vocabulary of 10 civilization-related concepts, creating a symbolic communication framework for AI agents.

## ✨ Key Features

- 🧠 **Neural Communication Protocol**: Sender-Receiver architecture with learned embeddings
- 🗳️ **Mediator Consensus System**: Multi-agent validation (66% approval threshold)
- 💬 **Dual Chat Modes**:
  - Concept Mode (low-level concept exchange)
  - Full Chat Mode (natural language via GPT-2)
- 🌐 **Public API Access**: FastAPI backend with ngrok tunneling
- 📊 **Simulation Visualizations**: Matplotlib-based training visualizations
- 🚀 **Google Colab Ready**: Zero-setup deployment in Colab notebooks

## 🗣️ Concept Vocabulary

The system communicates using 10 fundamental civilization concepts:

| ID | Concept | Theme |
|----|---------|-------|
| 0 | peace | Cooperation |
| 1 | war | Conflict |
| 2 | trade | Exchange |
| 3 | alliance | Partnership |
| 4 | betrayal | Deception |
| 5 | technology | Progress |
| 6 | resources | Assets |
| 7 | freedom | Liberty |
| 8 | control | Authority |
| 9 | unity | Cohesion |

## 🚀 Quick Start

### Prerequisites

- Python 3.7+
- Google Colab account (recommended) OR local Python environment
- ngrok account (free tier works) - [Sign up here](https://ngrok.com/)

### Installation

#### Option A: Google Colab (Recommended)

1. Open `civ_agi_sandbox_colab_chat_auth.ipynb` in Google Colab
2. Run the first cell to install dependencies
3. Paste your ngrok auth token when prompted
4. Follow the notebook instructions

#### Option B: Local Setup

```bash
# Clone the repository
git clone https://github.com/KURIANGEORGE57/CIVILIZATIONAGI.git
cd CIVILIZATIONAGI

# Install dependencies
pip install -r requirements.txt

# Set up ngrok
# Get your token from https://dashboard.ngrok.com/get-started/your-authtoken
export NGROK_AUTH_TOKEN="your_token_here"

# Run the notebook
jupyter notebook civ_agi_sandbox_colab_chat_auth.ipynb
```

## 📖 Usage

### API Endpoints

Once the server is running, you'll get a public URL (e.g., `https://xxxx.ngrok.io`). The API provides three endpoints:

#### 1. `/run` - Run Simulation
Execute a full training simulation with visualization.

```python
import requests

response = requests.post("https://your-ngrok-url/run", json={
    "epochs": 50,
    "grid_size": 10,
    "num_senders": 5,
    "num_receivers": 5
})

# Returns base64-encoded PNG image of simulation results
print(response.json()["status"])
```

#### 2. `/message` - Concept Chat
Send and receive concept-level messages.

```python
response = requests.post("https://your-ngrok-url/message", json={
    "concept": 0  # Send "peace"
})

print(response.json())
# {
#   "original_concept": 0,
#   "original_word": "peace",
#   "reply_concept": 9,
#   "reply_word": "unity",
#   "mediator_approved": true
# }
```

#### 3. `/chat` - Natural Language Chat
Full conversational interface with GPT-2.

```python
response = requests.post("https://your-ngrok-url/chat", json={
    "text": "Let's discuss peace and trade"
})

print(response.json())
# {
#   "user_text": "Let's discuss peace and trade",
#   "sender_concept": "peace",
#   "receiver_concept": "trade",
#   "reply_text": "I think cooperation is essential...",
#   "mediator_approved": true
# }
```

### Interactive Chat UI

The notebook includes a built-in chat interface:

```python
# Run the last cell in the notebook
chat_ui_colab()

# Choose mode:
# [1] Concept Mode - Use concept IDs (0-9) or words ("peace", "war")
# [2] Full Chat Mode - Natural language conversation
```

## 🏗️ Architecture

The system consists of four main neural components:

- **Sender Network**: Embedding layer + linear transformation with tanh activation
- **Receiver Network**: Linear layer with softmax classification
- **Mediator Network**: Similarity-based voting using dot product
- **GridworldEnv**: Environment coordinator managing all agents

For detailed architecture information, see [ARCHITECTURE.md](ARCHITECTURE.md).

## 🛠️ Technology Stack

- **Deep Learning**: PyTorch
- **NLP**: Hugging Face Transformers (GPT-2)
- **Web Framework**: FastAPI
- **Server**: Uvicorn (ASGI)
- **Tunneling**: ngrok (pyngrok)
- **Visualization**: Matplotlib
- **Data Processing**: Pandas, NumPy
- **Async Support**: nest-asyncio (Colab compatibility)

## 📁 Project Structure

```
CIVILIZATIONAGI/
├── civ_agi_sandbox_colab_chat_auth.ipynb  # Main Colab notebook
├── README.md                               # This file
├── requirements.txt                        # Python dependencies
├── ARCHITECTURE.md                         # Detailed system design
└── API_DOCS.md                            # Complete API documentation
```

## 🧪 Research Applications

This project can be used to explore:

- **Emergent Communication**: How do agents develop shared meaning?
- **Consensus Mechanisms**: Multi-agent validation and voting systems
- **Concept Grounding**: Mapping language to abstract representations
- **AI Safety**: Communication protocols and alignment
- **Multi-Agent Systems**: Coordination and cooperation strategies

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- [ ] Expand concept vocabulary beyond 10 items
- [ ] Implement conversation history persistence
- [ ] Add more sophisticated mediator voting algorithms
- [ ] Support for multi-turn conversations with context
- [ ] Visualization of concept embedding space
- [ ] Fine-tuning capabilities during conversation
- [ ] Docker deployment support
- [ ] Unit and integration tests

## 📄 License

This project is open source. Please add an appropriate license file for your use case.

## 🙏 Acknowledgments

- Built for Google Colab rapid prototyping
- Uses Hugging Face's excellent Transformers library
- Inspired by research in emergent communication and multi-agent systems

## 📚 Documentation

- [Architecture Details](ARCHITECTURE.md)
- [API Documentation](API_DOCS.md)

## 🐛 Issues & Support

If you encounter issues or have questions:
1. Check the documentation files
2. Review the notebook comments
3. Open an issue on GitHub

---

**Author**: KURIANGEORGE57
**Last Updated**: 2025-01-17
**Status**: Experimental Research Project
