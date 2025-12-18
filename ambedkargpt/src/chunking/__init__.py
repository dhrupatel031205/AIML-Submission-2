"""
Chunking module for semantic text segmentation.

Implements Algorithm 1 from the SEMRAG paper for semantic chunking
via cosine similarity of sentence embeddings.
"""

from .semantic_chunker import SemanticChunker
from .buffer_merger import BufferMerger

__all__ = ['SemanticChunker', 'BufferMerger']
