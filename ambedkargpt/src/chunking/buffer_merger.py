"""
Buffer Merger for contextual sentence merging.

Implements the buffer merging functionality to preserve contextual continuity
in semantic chunking as described in the SEMRAG paper.
"""

import re
from typing import List
import nltk
from nltk.tokenize import sent_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class BufferMerger:
    """
    Implements buffer merging to preserve contextual continuity when chunking.
    
    This class merges adjacent sentences within a buffer size to maintain
    context while ensuring semantic coherence.
    """
    
    def __init__(self, buffer_size: int = 2):
        """
        Initialize the BufferMerger.
        
        Args:
            buffer_size (int): Number of adjacent sentences to merge
        """
        self.buffer_size = buffer_size
    
    def merge_sentences(self, sentences: List[str]) -> List[str]:
        """
        Apply buffer merging to a list of sentences.
        
        Args:
            sentences (List[str]): List of individual sentences
            
        Returns:
            List[str]: List of merged sentence groups
        """
        if len(sentences) <= 1:
            return sentences
        
        merged_sentences = []
        
        for i in range(len(sentences)):
            # Calculate buffer range
            start_idx = max(0, i - self.buffer_size // 2)
            end_idx = min(len(sentences), i + self.buffer_size // 2 + 1)
            
            # Merge sentences in buffer
            buffer_sentences = sentences[start_idx:end_idx]
            merged_sentence = " ".join(buffer_sentences).strip()
            
            # Clean up extra whitespace
            merged_sentence = re.sub(r'\s+', ' ', merged_sentence)
            
            merged_sentences.append(merged_sentence)
        
        return merged_sentences
    
    def split_document(self, document: str) -> List[str]:
        """
        Split document into sentences and apply buffer merging.
        
        Args:
            document (str): Input document text
            
        Returns:
            List[str]: List of buffer-merged sentences
        """
        # Clean the document
        document = re.sub(r'\s+', ' ', document.strip())
        
        # Split into sentences
        sentences = sent_tokenize(document)
        
        # Apply buffer merging
        merged_sentences = self.merge_sentences(sentences)
        
        return merged_sentences
    
    def validate_buffer_size(self, buffer_size: int) -> bool:
        """
        Validate buffer size parameter.
        
        Args:
            buffer_size (int): Buffer size to validate
            
        Returns:
            bool: True if valid
        """
        return isinstance(buffer_size, int) and buffer_size >= 0
