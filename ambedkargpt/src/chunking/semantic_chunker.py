"""
Semantic Chunker implementing Algorithm 1 from SEMRAG paper.

This module implements semantic chunking via cosine similarity of sentence embeddings,
following the exact algorithm described in the SEMRAG research paper.
"""

import math
import pickle
from typing import List, Dict, Any, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import GPT2TokenizerFast
from loguru import logger

from .buffer_merger import BufferMerger


class SemanticChunker:
    """
    Implements Algorithm 1: Semantic Chunking via LLM Embedding and Cosine Similarity.
    
    This class groups sentences based on semantic similarity using cosine distance
    between sentence embeddings, following the SEMRAG paper approach.
    """
    
    def __init__(
        self,
        similarity_threshold: float = 0.3,
        buffer_size: int = 2,
        max_tokens: int = 1024,
        sub_chunk_tokens: int = 128,
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize the SemanticChunker.
        
        Args:
            similarity_threshold (float): Threshold θ for cosine distance
            buffer_size (int): Buffer size b for contextual merging
            max_tokens (int): Maximum tokens per chunk T_max
            sub_chunk_tokens (int): Token size for overlapping sub-chunks
            embedding_model (str): Name of the sentence embedding model
        """
        self.similarity_threshold = similarity_threshold
        self.buffer_size = buffer_size
        self.max_tokens = max_tokens
        self.sub_chunk_tokens = sub_chunk_tokens
        
        # Initialize models
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        
        # Initialize buffer merger
        self.buffer_merger = BufferMerger(buffer_size)
        
        logger.info("SemanticChunker initialized successfully")
    
    def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in a text string.
        
        Args:
            text (str): Input text
            
        Returns:
            int: Number of tokens
        """
        return len(self.tokenizer.encode(text))
    
    def buffer_merge(self, sentences: List[str]) -> List[str]:
        """
        Apply buffer merging to preserve contextual continuity.
        
        Args:
            sentences (List[str]): List of sentences
            
        Returns:
            List[str]: Buffer-merged sentences
        """
        return self.buffer_merger.merge_sentences(sentences)
    
    def compute_cosine_distances(self, embeddings: np.ndarray) -> List[float]:
        """
        Compute cosine distances between consecutive embeddings.
        
        Args:
            embeddings (np.ndarray): Sentence embeddings
            
        Returns:
            List[float]: List of cosine distances
        """
        distances = []
        for i in range(len(embeddings) - 1):
            # Cosine distance = 1 - cosine similarity
            similarity = cosine_similarity(
                embeddings[i].reshape(1, -1),
                embeddings[i + 1].reshape(1, -1)
            )[0][0]
            distance = 1 - similarity
            distances.append(distance)
        
        return distances
    
    def split_with_overlap(self, chunk: List[str]) -> List[List[str]]:
        """
        Split a large chunk into smaller overlapping sub-chunks.
        
        Args:
            chunk (List[str]): Original chunk that exceeds token limit
            
        Returns:
            List[List[str]]: List of overlapping sub-chunks
        """
        chunk_text = " ".join(chunk)
        tokens = self.tokenizer.encode(chunk_text)
        
        if len(tokens) <= self.max_tokens:
            return [chunk]
        
        sub_chunks = []
        start_idx = 0
        
        while start_idx < len(tokens):
            end_idx = min(start_idx + self.max_tokens, len(tokens))
            sub_tokens = tokens[start_idx:end_idx]
            sub_text = self.tokenizer.decode(sub_tokens)
            
            # Split back into sentences (approximate)
            sub_sentences = sub_text.split('. ')
            sub_sentences = [s.strip() + '.' for s in sub_sentences if s.strip()]
            
            if sub_sentences:
                sub_chunks.append(sub_sentences)
            
            # Move start index for overlap
            if end_idx >= len(tokens):
                break
            
            # Calculate overlap tokens
            overlap_tokens = min(self.sub_chunk_tokens, len(tokens) - end_idx)
            start_idx = end_idx - overlap_tokens
        
        return sub_chunks
    
    def chunk_document(self, document: str) -> List[Dict[str, Any]]:
        """
        Apply Algorithm 1 to chunk a document into semantically coherent chunks.
        
        Args:
            document (str): Input document text
            
        Returns:
            List[Dict[str, Any]]: List of chunks with metadata
        """
        logger.info("Starting semantic chunking process")
        
        # Step 1: Split document into sentences
        logger.info("Splitting document into sentences")
        sentences = self.buffer_merger.split_document(document)
        logger.info(f"Split into {len(sentences)} sentences")
        
        if len(sentences) == 0:
            logger.warning("No sentences found in document")
            return []
        
        # Step 2: Apply buffer merging for contextual continuity
        logger.info(f"Applying buffer merging with buffer size {self.buffer_size}")
        merged_sentences = self.buffer_merge(sentences)
        logger.info(f"After buffer merging: {len(merged_sentences)} sentences")
        
        # Step 3: Generate embeddings for all sentences
        logger.info("Generating sentence embeddings")
        embeddings = self.embedding_model.encode(
            merged_sentences,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        logger.info(f"Generated embeddings with shape: {embeddings.shape}")
        
        # Step 4: Compute cosine distances between consecutive sentences
        logger.info("Computing cosine distances")
        distances = self.compute_cosine_distances(embeddings)
        logger.info(f"Computed {len(distances)} distances")
        
        # Step 5: Group sentences into chunks based on similarity threshold
        logger.info(f"Grouping sentences with threshold {self.similarity_threshold}")
        chunks = []
        current_chunk = []
        
        for i, sentence in enumerate(merged_sentences):
            current_chunk.append(sentence)
            
            # Check if we should start a new chunk
            if i < len(distances):
                if distances[i] >= self.similarity_threshold:
                    # End current chunk and start new one
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = []
        
        # Add the last chunk
        if current_chunk:
            chunks.append(current_chunk)
        
        logger.info(f"Created {len(chunks)} initial chunks")
        
        # Step 6: Apply token limits and split large chunks if needed
        logger.info("Applying token limits and splitting large chunks")
        final_chunks = []
        
        for i, chunk in enumerate(chunks):
            chunk_tokens = sum(self.count_tokens(sentence) for sentence in chunk)
            
            if chunk_tokens <= self.max_tokens:
                final_chunks.append({
                    'id': i,
                    'sentences': chunk,
                    'text': ' '.join(chunk),
                    'token_count': chunk_tokens,
                    'embedding': self.embedding_model.encode([' '.join(chunk)])[0]
                })
            else:
                logger.info(f"Splitting large chunk {i} ({chunk_tokens} tokens)")
                sub_chunks = self.split_with_overlap(chunk)
                
                for j, sub_chunk in enumerate(sub_chunks):
                    sub_chunk_text = ' '.join(sub_chunk)
                    sub_chunk_tokens = self.count_tokens(sub_chunk_text)
                    
                    final_chunks.append({
                        'id': f"{i}_{j}",
                        'sentences': sub_chunk,
                        'text': sub_chunk_text,
                        'token_count': sub_chunk_tokens,
                        'embedding': self.embedding_model.encode([sub_chunk_text])[0],
                        'parent_chunk': i
                    })
        
        logger.info(f"Final chunk count: {len(final_chunks)}")
        
        # Add metadata
        for chunk in final_chunks:
            chunk['metadata'] = {
                'similarity_threshold': self.similarity_threshold,
                'buffer_size': self.buffer_size,
                'max_tokens': self.max_tokens
            }
        
        return final_chunks
    
    def save_chunks(self, chunks: List[Dict[str, Any]], filepath: str):
        """
        Save chunks to a file.
        
        Args:
            chunks (List[Dict[str, Any]]): List of chunks
            filepath (str): Path to save the chunks
        """
        logger.info(f"Saving {len(chunks)} chunks to {filepath}")
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_chunks = []
        for chunk in chunks:
            chunk_copy = chunk.copy()
            chunk_copy['embedding'] = chunk_copy['embedding'].tolist()
            serializable_chunks.append(chunk_copy)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            import json
            json.dump(serializable_chunks, f, indent=2, ensure_ascii=False)
        
        logger.info("Chunks saved successfully")
    
    def load_chunks(self, filepath: str) -> List[Dict[str, Any]]:
        """
        Load chunks from a file.
        
        Args:
            filepath (str): Path to the chunks file
            
        Returns:
            List[Dict[str, Any]]: List of chunks
        """
        logger.info(f"Loading chunks from {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            import json
            chunks = json.load(f)
        
        # Convert lists back to numpy arrays
        for chunk in chunks:
            chunk['embedding'] = np.array(chunk['embedding'])
        
        logger.info(f"Loaded {len(chunks)} chunks")
        return chunks
    
    def get_chunk_statistics(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about the chunks.
        
        Args:
            chunks (List[Dict[str, Any]]): List of chunks
            
        Returns:
            Dict[str, Any]: Statistics dictionary
        """
        if not chunks:
            return {}
        
        token_counts = [chunk['token_count'] for chunk in chunks]
        sentence_counts = [len(chunk['sentences']) for chunk in chunks]
        
        stats = {
            'total_chunks': len(chunks),
            'total_tokens': sum(token_counts),
            'avg_tokens_per_chunk': np.mean(token_counts),
            'max_tokens_per_chunk': max(token_counts),
            'min_tokens_per_chunk': min(token_counts),
            'avg_sentences_per_chunk': np.mean(sentence_counts),
            'total_sentences': sum(sentence_counts)
        }
        
        return stats
