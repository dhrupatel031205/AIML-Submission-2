"""
Pipeline module for the main AmbedkarGPT system.

Integrates all components - chunking, graph construction,
retrieval, and LLM integration into a unified pipeline.
"""

from .ambedkargpt import AmbedkarGPT

__all__ = ['AmbedkarGPT']
