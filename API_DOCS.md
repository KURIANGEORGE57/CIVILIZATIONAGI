# CIVILIZATIONAGI API Documentation

Complete API reference for the CIVILIZATIONAGI FastAPI server.

## Table of Contents

- [Getting Started](#getting-started)
- [Base URL](#base-url)
- [Authentication](#authentication)
- [Endpoints](#endpoints)
  - [POST /run](#post-run)
  - [POST /message](#post-message)
  - [POST /chat](#post-chat)
- [Data Models](#data-models)
- [Error Handling](#error-handling)
- [Rate Limits](#rate-limits)
- [Examples](#examples)

---

## Getting Started

The CIVILIZATIONAGI API provides three main endpoints for interacting with the multi-agent neural communication system:

1. **`/run`** - Execute training simulations with visualizations
2. **`/message`** - Send/receive concept-level messages
3. **`/chat`** - Natural language conversation interface

All endpoints accept JSON payloads and return JSON responses.

---

## Base URL

When running the notebook, the server is exposed via ngrok tunneling:

```
https://<random-id>.ngrok-free.app
```

Example:
```
https://abc123xyz.ngrok-free.app
```

The exact URL is printed when you run the notebook cell that starts the server:
```python
🚀 Public FastAPI server running at: https://abc123xyz.ngrok-free.app
```

---

## Authentication

**Current Version**: No authentication required (public access)

**Security Note**: The ngrok tunnel is publicly accessible. For production deployments, consider adding:
- API key authentication
- OAuth2/JWT tokens
- IP whitelisting
- Rate limiting

---

## Endpoints

### POST /run

Execute a full simulation with configurable parameters and receive a visualization.

#### Request

**URL**: `POST /run`

**Headers**:
```
Content-Type: application/json
```

**Body Parameters**:

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `epochs` | integer | No | 50 | Number of training iterations |
| `grid_size` | integer | No | 10 | Size of simulation grid |
| `num_senders` | integer | No | 5 | Number of sender agents |
| `num_receivers` | integer | No | 5 | Number of receiver agents |
| `num_mediators` | integer | No | 3 | Number of mediator voters |
| `vocab_size` | integer | No | 10 | Size of concept vocabulary |
| `embed_dim` | integer | No | 8 | Embedding dimension |
| `consensus` | float | No | 0.66 | Consensus threshold (0-1) |

**Example Request**:
```json
{
  "epochs": 100,
  "grid_size": 15,
  "num_senders": 10,
  "num_receivers": 10
}
```

#### Response

**Status Code**: `200 OK`

**Body**:
```json
{
  "status": "Simulation complete",
  "image": "<base64-encoded PNG string>"
}
```

**Fields**:
- `status` (string): Simulation status message
- `image` (string): Base64-encoded PNG image of simulation visualization

**Example Response**:
```json
{
  "status": "Simulation complete",
  "image": "iVBORw0KGgoAAAANSUhEUgAAAAUA..."
}
```

#### Usage Example

**Python**:
```python
import requests
import base64
from PIL import Image
import io

url = "https://your-ngrok-url.ngrok-free.app/run"
payload = {
    "epochs": 100,
    "grid_size": 15
}

response = requests.post(url, json=payload)
data = response.json()

# Decode and display image
img_data = base64.b64decode(data["image"])
img = Image.open(io.BytesIO(img_data))
img.show()
```

**cURL**:
```bash
curl -X POST https://your-ngrok-url.ngrok-free.app/run \
  -H "Content-Type: application/json" \
  -d '{"epochs": 100, "grid_size": 15}'
```

**JavaScript**:
```javascript
const response = await fetch('https://your-ngrok-url.ngrok-free.app/run', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({epochs: 100, grid_size: 15})
});

const data = await response.json();
console.log(data.status);

// Display image
const img = document.createElement('img');
img.src = `data:image/png;base64,${data.image}`;
document.body.appendChild(img);
```

---

### POST /message

Send a concept-level message and receive a reply with mediator validation.

#### Request

**URL**: `POST /message`

**Headers**:
```
Content-Type: application/json
```

**Body Parameters**:

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `concept` | integer | No | Random | Concept ID (0-9) to send |

**Concept IDs**:
| ID | Concept |
|----|---------|
| 0 | peace |
| 1 | war |
| 2 | trade |
| 3 | alliance |
| 4 | betrayal |
| 5 | technology |
| 6 | resources |
| 7 | freedom |
| 8 | control |
| 9 | unity |

**Example Request**:
```json
{
  "concept": 0
}
```

#### Response

**Status Code**: `200 OK`

**Body**:
```json
{
  "original_concept": 0,
  "original_word": "peace",
  "reply_concept": 9,
  "reply_word": "unity",
  "mediator_approved": true
}
```

**Fields**:
- `original_concept` (integer): Concept ID sent by sender (0-9)
- `original_word` (string): Human-readable concept name
- `reply_concept` (integer): Concept ID interpreted by receiver (0-9)
- `reply_word` (string): Human-readable reply concept
- `mediator_approved` (boolean): Whether mediators approved the communication

#### Usage Example

**Python**:
```python
import requests

url = "https://your-ngrok-url.ngrok-free.app/message"

# Send "peace" concept
response = requests.post(url, json={"concept": 0})
data = response.json()

print(f"Sent: {data['original_word']}")
print(f"Received: {data['reply_word']}")
print(f"Approved: {data['mediator_approved']}")

# Output:
# Sent: peace
# Received: unity
# Approved: True
```

**cURL**:
```bash
curl -X POST https://your-ngrok-url.ngrok-free.app/message \
  -H "Content-Type: application/json" \
  -d '{"concept": 0}'
```

**JavaScript**:
```javascript
const response = await fetch('https://your-ngrok-url.ngrok-free.app/message', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({concept: 0})
});

const data = await response.json();
console.log(`${data.original_word} → ${data.reply_word} (${data.mediator_approved ? '✓' : '✗'})`);
```

---

### POST /chat

Natural language conversation interface with GPT-2 powered responses.

#### Request

**URL**: `POST /chat`

**Headers**:
```
Content-Type: application/json
```

**Body Parameters**:

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `text` | string | No | "Hello" | Natural language input message |

**Example Request**:
```json
{
  "text": "Let's discuss peace and unity"
}
```

#### Response

**Status Code**: `200 OK`

**Body**:
```json
{
  "user_text": "Let's discuss peace and unity",
  "sender_concept": "peace",
  "receiver_concept": "unity",
  "reply_text": "I think that cooperation and understanding are essential for building lasting peace.",
  "mediator_approved": true
}
```

**Fields**:
- `user_text` (string): Original user input
- `sender_concept` (string): Concept extracted from user text
- `receiver_concept` (string): Concept interpreted by receiver
- `reply_text` (string): GPT-2 generated natural language response
- `mediator_approved` (boolean): Whether mediators approved the concept communication

**Concept Extraction Logic**:
The system uses keyword matching to extract concepts from user text:
1. Convert user text to lowercase
2. Search for concept keywords ("peace", "war", "trade", etc.)
3. Use the first matched concept
4. If no match, select a random concept

#### Usage Example

**Python**:
```python
import requests

url = "https://your-ngrok-url.ngrok-free.app/chat"

response = requests.post(url, json={
    "text": "I want to talk about peace and trade"
})

data = response.json()

print(f"You: {data['user_text']}")
print(f"Concepts: {data['sender_concept']} → {data['receiver_concept']}")
print(f"Agent: {data['reply_text']}")
print(f"Mediator: {'✅ Approved' if data['mediator_approved'] else '❌ Blocked'}")

# Output:
# You: I want to talk about peace and trade
# Concepts: peace → trade
# Agent: I believe that economic cooperation can strengthen peaceful relations...
# Mediator: ✅ Approved
```

**cURL**:
```bash
curl -X POST https://your-ngrok-url.ngrok-free.app/chat \
  -H "Content-Type: application/json" \
  -d '{"text": "I want to talk about peace and trade"}'
```

**JavaScript**:
```javascript
const response = await fetch('https://your-ngrok-url.ngrok-free.app/chat', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({text: "I want to talk about peace and trade"})
});

const data = await response.json();
console.log(`Agent: ${data.reply_text}`);
console.log(`(${data.sender_concept} → ${data.receiver_concept})`);
```

---

## Data Models

### Concept Vocabulary

The system uses a fixed vocabulary of 10 concepts:

```json
{
  "0": "peace",
  "1": "war",
  "2": "trade",
  "3": "alliance",
  "4": "betrayal",
  "5": "technology",
  "6": "resources",
  "7": "freedom",
  "8": "control",
  "9": "unity"
}
```

### Configuration Defaults

```json
{
  "grid_size": 10,
  "num_senders": 5,
  "num_receivers": 5,
  "num_mediators": 3,
  "epochs": 50,
  "consensus": 0.66,
  "vocab_size": 10,
  "embed_dim": 8
}
```

---

## Error Handling

### HTTP Status Codes

| Code | Description | When It Occurs |
|------|-------------|----------------|
| 200 | OK | Successful request |
| 400 | Bad Request | Invalid JSON payload |
| 422 | Unprocessable Entity | Invalid parameter types |
| 500 | Internal Server Error | Server-side error |

### Error Response Format

```json
{
  "detail": "Error message here"
}
```

### Common Errors

#### Invalid Concept ID

**Request**:
```json
{"concept": 15}  // Out of range (valid: 0-9)
```

**Note**: Currently no validation; will use random concept as fallback

#### Invalid JSON

**Request**:
```
{invalid json}
```

**Response**:
```json
{
  "detail": "Invalid JSON payload"
}
```

#### Missing Content-Type Header

**Request** (without header):
```bash
curl -X POST https://url/message -d '{"concept": 0}'
```

**Solution**: Always include `Content-Type: application/json`

---

## Rate Limits

**Current Version**: No rate limiting implemented

**Recommendations for Production**:
- Implement rate limiting (e.g., 100 requests/minute per IP)
- Use Redis or in-memory cache for tracking
- Return `429 Too Many Requests` when limit exceeded

**Example with FastAPI rate limiting**:
```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/message")
@limiter.limit("100/minute")
async def message(request: Request):
    # ... endpoint logic
```

---

## Examples

### Complete Conversation Flow

```python
import requests

BASE_URL = "https://your-ngrok-url.ngrok-free.app"

# 1. Start with simulation
sim_response = requests.post(f"{BASE_URL}/run", json={"epochs": 50})
print(f"Simulation: {sim_response.json()['status']}")

# 2. Send concept-level message
msg_response = requests.post(f"{BASE_URL}/message", json={"concept": 0})
msg_data = msg_response.json()
print(f"Concept Chat: {msg_data['original_word']} → {msg_data['reply_word']}")

# 3. Natural language conversation
chat_response = requests.post(f"{BASE_URL}/chat", json={
    "text": "What do you think about peace?"
})
chat_data = chat_response.json()
print(f"NL Chat: {chat_data['reply_text']}")
```

### Batch Concept Testing

```python
import requests

BASE_URL = "https://your-ngrok-url.ngrok-free.app"

# Test all 10 concepts
results = []
for concept_id in range(10):
    response = requests.post(f"{BASE_URL}/message", json={"concept": concept_id})
    data = response.json()
    results.append({
        "sent": data["original_word"],
        "received": data["reply_word"],
        "approved": data["mediator_approved"]
    })

# Analyze results
approval_rate = sum(r["approved"] for r in results) / len(results)
print(f"Approval Rate: {approval_rate:.1%}")

for r in results:
    status = "✅" if r["approved"] else "❌"
    print(f"{status} {r['sent']} → {r['received']}")
```

### Async Requests (Python)

```python
import asyncio
import aiohttp

async def send_message(session, concept_id):
    url = "https://your-ngrok-url.ngrok-free.app/message"
    async with session.post(url, json={"concept": concept_id}) as response:
        return await response.json()

async def main():
    async with aiohttp.ClientSession() as session:
        tasks = [send_message(session, i) for i in range(10)]
        results = await asyncio.gather(*tasks)

        for data in results:
            print(f"{data['original_word']} → {data['reply_word']}")

asyncio.run(main())
```

---

## Interactive Testing

### Postman Collection

Import this into Postman for quick testing:

```json
{
  "info": {
    "name": "CIVILIZATIONAGI",
    "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
  },
  "item": [
    {
      "name": "Run Simulation",
      "request": {
        "method": "POST",
        "url": "{{base_url}}/run",
        "header": [{"key": "Content-Type", "value": "application/json"}],
        "body": {
          "mode": "raw",
          "raw": "{\"epochs\": 50, \"grid_size\": 10}"
        }
      }
    },
    {
      "name": "Send Message",
      "request": {
        "method": "POST",
        "url": "{{base_url}}/message",
        "header": [{"key": "Content-Type", "value": "application/json"}],
        "body": {
          "mode": "raw",
          "raw": "{\"concept\": 0}"
        }
      }
    },
    {
      "name": "Chat",
      "request": {
        "method": "POST",
        "url": "{{base_url}}/chat",
        "header": [{"key": "Content-Type", "value": "application/json"}],
        "body": {
          "mode": "raw",
          "raw": "{\"text\": \"Let's discuss peace\"}"
        }
      }
    }
  ],
  "variable": [
    {
      "key": "base_url",
      "value": "https://your-ngrok-url.ngrok-free.app"
    }
  ]
}
```

### OpenAPI/Swagger Documentation

FastAPI automatically generates interactive API docs. Access them at:

```
https://your-ngrok-url.ngrok-free.app/docs
```

This provides:
- Interactive request testing
- Automatic request/response validation
- Schema inspection
- Try-it-out functionality

---

## Changelog

### Version 1.0 (Current)

**Features**:
- POST `/run` - Simulation endpoint
- POST `/message` - Concept messaging
- POST `/chat` - Natural language chat
- Base64 image responses
- GPT-2 text generation
- Mediator consensus voting

**Limitations**:
- No authentication
- No rate limiting
- No input validation
- No error logging
- Synchronous processing (no queuing)

### Future Versions (Planned)

**v1.1**:
- [ ] Input validation for concept IDs
- [ ] Better error messages
- [ ] Request logging

**v2.0**:
- [ ] Authentication (API keys)
- [ ] Rate limiting
- [ ] Conversation history
- [ ] Streaming responses
- [ ] WebSocket support

---

## Support & Feedback

**Issues**: Report bugs or request features via GitHub Issues

**Questions**: See [README.md](README.md) and [ARCHITECTURE.md](ARCHITECTURE.md)

**Contributing**: Pull requests welcome!

---

**Last Updated**: 2025-01-17
**API Version**: 1.0
**Maintained By**: KURIANGEORGE57
