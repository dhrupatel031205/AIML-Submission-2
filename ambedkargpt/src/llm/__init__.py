"""
LLM module for language model integration.

Implements LLM client, prompt templates, and answer generation
for integrating with local LLMs like Ollama, Llama3, Mistral.
"""

from .llm_client import LLMClient
from .prompt_templates import PromptTemplates
from .answer_generator import AnswerGenerator

__all__ = ['LLMClient', 'PromptTemplates', 'AnswerGenerator']
