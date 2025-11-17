"""
CIVILIZATIONAGI: The Interface Layer (The Bridge)
==================================================

Layer 4: Translates the alien "Neural Language" into Human Language.

This layer uses GPT-2 to generate narrative histories from the raw
concept communications between agents.

Example:
    Raw Data: Sender: 0 (Peace) -> Receiver: 0 (Peace) | Mediators: Approved

    GPT-2 Output: "The High Council has convened. A proposal for lasting
                   peace was put forward and, after deliberation, was
                   unanimously accepted by the delegates."
"""

from transformers import pipeline, GPT2LMHeadModel, GPT2Tokenizer
import torch
from typing import Dict, Optional
import warnings

# Suppress transformers warnings
warnings.filterwarnings("ignore", category=UserWarning)


class NarrativeGenerator:
    """
    The Bridge: Converts neural communication to human-readable narratives.

    Uses GPT-2 to act as a "narrator" that describes what's happening in
    the civilization simulation.
    """

    def __init__(self, model_name: str = "gpt2", device: str = "cpu"):
        """
        Initialize the narrative generator.

        Args:
            model_name: HuggingFace model name (default: "gpt2" - 124M params)
            device: 'cpu' or 'cuda'
        """
        self.device = device
        self.model_name = model_name

        # Load GPT-2 model and tokenizer
        print(f"Loading {model_name} for narrative generation...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name).to(device)

        # Set pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()

        # Narrative templates for different scenarios
        self.templates = {
            "approved_understood": [
                "The {sender_word} proposal was clearly communicated and understood as {receiver_word}. The council unanimously approved.",
                "A message regarding {sender_word} was sent and correctly interpreted as {receiver_word}. The mediators endorsed this communication.",
                "The delegation discussed {sender_word}, which was properly understood as {receiver_word} by all parties. Consensus was reached.",
            ],
            "approved_misunderstood": [
                "The {sender_word} proposal was sent, but was interpreted as {receiver_word} by the receiver. Despite the confusion, the mediators approved.",
                "Communication breakdown: {sender_word} was misinterpreted as {receiver_word}, yet the council still reached consensus.",
                "A message about {sender_word} was understood differently as {receiver_word}, but the mediators found common ground.",
            ],
            "rejected": [
                "The {sender_word} proposal was rejected by the council. The message failed to achieve consensus.",
                "Mediators blocked the {sender_word} communication. The proposal did not meet approval standards.",
                "The council could not reach agreement on the {sender_word} matter. The message was dismissed.",
            ]
        }

    def generate_narrative(
        self,
        result: Dict,
        max_length: int = 100,
        use_gpt2: bool = False
    ) -> str:
        """
        Generate a narrative from a communication result.

        Args:
            result: Result dictionary from environment.step()
            max_length: Maximum length of generated text
            use_gpt2: If True, use GPT-2 generation; else use templates

        Returns:
            narrative: Human-readable description
        """
        sender_word = result["sender_word"]
        receiver_word = result["receiver_word"]
        approved = result["mediator_approved"]
        understood = result["understood"]

        if use_gpt2:
            return self._generate_with_gpt2(result, max_length)
        else:
            return self._generate_with_template(result)

    def _generate_with_template(self, result: Dict) -> str:
        """Generate narrative using predefined templates"""
        import random

        sender_word = result["sender_word"]
        receiver_word = result["receiver_word"] if result["receiver_word"] else "unknown"
        approved = result["mediator_approved"]
        understood = result["understood"]

        # Select template based on scenario
        if approved and understood:
            templates = self.templates["approved_understood"]
        elif approved and not understood:
            templates = self.templates["approved_misunderstood"]
        else:
            templates = self.templates["rejected"]

        # Pick random template and format
        template = random.choice(templates)
        narrative = template.format(
            sender_word=sender_word,
            receiver_word=receiver_word
        )

        return narrative

    def _generate_with_gpt2(self, result: Dict, max_length: int) -> str:
        """Generate narrative using GPT-2"""
        sender_word = result["sender_word"]
        receiver_word = result["receiver_word"] if result["receiver_word"] else "nothing"
        approved = result["mediator_approved"]
        understood = result["understood"]
        vote_count = result["vote_count"]

        # Construct prompt
        if approved and understood:
            prompt = f"The High Council convened to discuss {sender_word}. The message was clearly understood as {receiver_word}. With {vote_count} votes in favor, the mediators"
        elif approved and not understood:
            prompt = f"A proposal regarding {sender_word} was sent but misinterpreted as {receiver_word}. Despite confusion, {vote_count} mediators"
        else:
            prompt = f"The council reviewed a {sender_word} proposal. Only {vote_count} mediators approved. The message"

        # Generate with GPT-2
        with torch.no_grad():
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_return_sequences=1,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )

            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return generated_text

    def generate_history(
        self,
        results: list,
        max_length: int = 50,
        use_gpt2: bool = False
    ) -> str:
        """
        Generate a narrative history from multiple communication steps.

        Args:
            results: List of result dictionaries
            max_length: Max length per narrative
            use_gpt2: Whether to use GPT-2

        Returns:
            history: Complete narrative history
        """
        narratives = []

        for i, result in enumerate(results):
            narrative = self.generate_narrative(result, max_length, use_gpt2)
            narratives.append(f"Turn {i+1}: {narrative}")

        history = "\n\n".join(narratives)
        return history

    def extract_concept_from_text(self, text: str, vocab: Dict) -> Optional[int]:
        """
        Extract a concept from user text using keyword matching.

        Args:
            text: User input text
            vocab: Vocabulary dictionary {id: word}

        Returns:
            concept_id: Extracted concept ID or None
        """
        text_lower = text.lower()

        # Reverse vocab for lookup
        reverse_vocab = {v: k for k, v in vocab.items()}

        # Try exact keyword matching
        for word, concept_id in reverse_vocab.items():
            if word in text_lower:
                return concept_id

        # No match found
        return None

    def generate_reply(
        self,
        user_text: str,
        receiver_concept: str,
        max_length: int = 50
    ) -> str:
        """
        Generate a conversational reply based on user input.

        Args:
            user_text: User's message
            receiver_concept: The concept the receiver decoded
            max_length: Maximum length of reply

        Returns:
            reply: Generated reply text
        """
        # Construct prompt
        prompt = f"User: {user_text}\nAgent (thinking about {receiver_concept}):"

        with torch.no_grad():
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

            outputs = self.model.generate(
                **inputs,
                max_length=len(inputs['input_ids'][0]) + max_length,
                num_return_sequences=1,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )

            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract agent's reply
        if "Agent" in generated_text:
            reply = generated_text.split("Agent")[-1].strip()
            # Remove the concept hint if it appears
            reply = reply.split(":")[1].strip() if ":" in reply else reply
        else:
            reply = generated_text.replace(user_text, "").strip()

        return reply


if __name__ == "__main__":
    # Test the narrative generator
    print("=" * 60)
    print("CIVILIZATIONAGI - Narrative Generator Test")
    print("=" * 60)

    # Initialize generator
    generator = NarrativeGenerator(model_name="gpt2", device="cpu")

    # Test vocabulary
    vocab = {
        0: "peace", 1: "war", 2: "trade", 3: "alliance", 4: "betrayal",
        5: "technology", 6: "resources", 7: "freedom", 8: "control", 9: "unity"
    }

    # Mock communication results
    test_results = [
        {
            "sender_word": "peace",
            "receiver_word": "peace",
            "mediator_approved": True,
            "understood": True,
            "vote_count": 3
        },
        {
            "sender_word": "war",
            "receiver_word": "conflict",
            "mediator_approved": True,
            "understood": False,
            "vote_count": 2
        },
        {
            "sender_word": "trade",
            "receiver_word": None,
            "mediator_approved": False,
            "understood": False,
            "vote_count": 1
        }
    ]

    print("\n" + "=" * 60)
    print("Testing Template-Based Narratives")
    print("=" * 60)

    for i, result in enumerate(test_results):
        narrative = generator.generate_narrative(result, use_gpt2=False)
        print(f"\nScenario {i+1}:")
        print(f"  Sender: {result['sender_word']}")
        print(f"  Receiver: {result['receiver_word']}")
        print(f"  Approved: {result['mediator_approved']}")
        print(f"  Understood: {result['understood']}")
        print(f"  Narrative: {narrative}")

    print("\n" + "=" * 60)
    print("Testing Concept Extraction")
    print("=" * 60)

    test_texts = [
        "Let's discuss peace and unity",
        "I'm concerned about war",
        "We need more resources"
    ]

    for text in test_texts:
        concept_id = generator.extract_concept_from_text(text, vocab)
        concept_word = vocab.get(concept_id, "unknown") if concept_id is not None else "none"
        print(f"  '{text}' -> {concept_word} ({concept_id})")

    print("\n" + "=" * 60)
    print("Narrative generator test complete!")
    print("=" * 60)
