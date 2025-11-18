# Contributing to CIVILIZATIONAGI

Thank you for your interest in contributing to CIVILIZATIONAGI! This document provides guidelines for contributing to the project.

## 🎯 Ways to Contribute

1. **Report Bugs** - Submit detailed bug reports
2. **Suggest Features** - Propose new features or enhancements
3. **Submit Code** - Fix bugs or implement features
4. **Improve Documentation** - Enhance or clarify documentation
5. **Share Research** - Contribute research findings or experiments

## 🐛 Reporting Bugs

When reporting bugs, please include:

- Clear description of the issue
- Steps to reproduce
- Expected vs actual behavior
- System information (OS, Python version, etc.)
- Relevant logs or error messages

## 💡 Suggesting Features

When suggesting features, please:

- Check if the feature already exists
- Explain the use case clearly
- Describe the expected behavior
- Consider backwards compatibility

## 🔨 Development Setup

```bash
# Clone the repository
git clone https://github.com/KURIANGEORGE57/CIVILIZATIONAGI.git
cd CIVILIZATIONAGI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"

# Run tests
python main.py test
```

## 📝 Code Style

- Follow PEP 8 style guidelines
- Use type hints for function signatures
- Write comprehensive docstrings (Google style)
- Keep functions focused and modular
- Add comments for complex logic

### Example:

```python
def compute_loss(
    sender_concept: torch.Tensor,
    receiver_concept: torch.Tensor,
    mediator_approved: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute reconstruction and mediator loss.

    Args:
        sender_concept: Original concept ID
        receiver_concept: Decoded concept ID
        mediator_approved: Whether mediators approved

    Returns:
        recon_loss: Reconstruction loss
        mediator_loss: Mediator penalty loss
    """
    # Implementation here
    pass
```

## 🧪 Testing

Before submitting a PR:

1. Run all tests: `python main.py test`
2. Test your specific changes
3. Check for import errors
4. Verify documentation is updated

## 📦 Pull Request Process

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes**
   - Write clear, focused commits
   - Add tests if applicable
   - Update documentation
4. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```
5. **Submit a Pull Request**
   - Provide clear description
   - Reference related issues
   - Include test results

### PR Title Format:
```
[Type] Brief description

Examples:
[Feature] Add Transformer-based encoder
[Fix] Resolve gradient explosion in training
[Docs] Update API documentation
[Refactor] Simplify mediator voting logic
```

### PR Description Template:
```markdown
## Changes
- What did you change?
- Why did you make this change?

## Testing
- How did you test these changes?
- What edge cases did you consider?

## Related Issues
Closes #123
```

## 🎓 Areas for Contribution

### High Priority

- [ ] Comprehensive test suite (pytest)
- [ ] Docker deployment configuration
- [ ] Performance benchmarking
- [ ] CI/CD pipeline setup
- [ ] Type checking with mypy

### Medium Priority

- [ ] Transformer-based agents
- [ ] Multi-turn conversation context
- [ ] Embedding visualization tools
- [ ] Fine-tuning GPT-2 on dialogues
- [ ] Reinforcement learning integration

### Research Projects

- [ ] Adversarial robustness analysis
- [ ] Emergent language evolution studies
- [ ] Cross-lingual concept transfer
- [ ] Theory of mind modeling
- [ ] Byzantine fault tolerance

## 📖 Documentation

When updating documentation:

- Keep it concise and clear
- Include code examples
- Update relevant files (README, ARCHITECTURE, API_DOCS, etc.)
- Check for broken links

## 🤝 Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the code, not the person
- Help create a welcoming environment

## 📬 Questions?

- Open an issue for questions
- Tag with `question` label
- Check existing issues first

## 🙏 Recognition

Contributors will be recognized in:
- Project README
- Release notes
- CONTRIBUTORS.md (coming soon)

---

Thank you for contributing to CIVILIZATIONAGI! Your efforts help advance multi-agent communication research. 🏛️
