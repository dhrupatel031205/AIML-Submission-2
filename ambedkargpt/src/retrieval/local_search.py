"""
Local Graph RAG Search implementing Equation 4 from SEMRAG paper.

D_retrieved = Top_k({v ∈ V, g ∈ G | sim(v, Q+H) > τ_e ∧ sim(g, v) > τ_d})

Implements local search that retrieves relevant entities and chunks based on
similarity thresholds and ranking.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from loguru import logger


class LocalGraphSearch:
    """
    Implements Local Graph RAG Search as per Equation 4 in SEMRAG.
    
    Retrieves relevant entities and chunks based on similarity thresholds:
    - τ_e: Entity similarity threshold
    - τ_d: Document similarity threshold
    """
    
    def __init__(self, 
                 embedding_model: str = "all-MiniLM-L6-v2",
                 entity_threshold: float = 0.5,
                 document_threshold: float = 0.4,
                 top_k: int = 5):
        """
        Initialize LocalGraphSearch.
        
        Args:
            embedding_model (str): Sentence embedding model
            entity_threshold (float): Entity similarity threshold τ_e
            document_threshold (float): Document similarity threshold τ_d
            top_k (int): Number of top results to retrieve
        """
        self.entity_threshold = entity_threshold
        self.document_threshold = document_threshold
        self.top_k = top_k
        
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        logger.info(f"LocalGraphSearch initialized with τ_e={entity_threshold}, τ_d={document_threshold}, top_k={top_k}")
    
    def search(self, 
              query: str,
              knowledge_graph: nx.Graph,
              chunks: List[Dict[str, Any]],
              history: Optional[str] = None) -> Dict[str, Any]:
        """
        Perform local graph RAG search (Equation 4).
        
        D_retrieved = Top_k({v ∈ V, g ∈ G | sim(v, Q+H) > τ_e ∧ sim(g, v) > τ_d})
        
        Args:
            query (str): User query
            knowledge_graph (nx.Graph): Knowledge graph with entities and relationships
            chunks (List[Dict[str, Any]]): Text chunks with embeddings
            history (Optional[str]): Conversation history
            
        Returns:
            Dict[str, Any]: Search results with entities and chunks
        """
        logger.info(f"Performing local search for query: '{query[:50]}...'")
        
        # Combine query and history
        query_with_history = self._combine_query_history(query, history)
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query_with_history])[0]
        
        # Step 1: Find entities with sim(v, Q+H) > τ_e
        relevant_entities = self._find_relevant_entities(
            knowledge_graph, query_embedding, self.entity_threshold
        )
        
        logger.info(f"Found {len(relevant_entities)} entities above entity threshold")
        
        # Step 2: Find chunks with sim(g, v) > τ_d for each relevant entity
        relevant_chunks = self._find_relevant_chunks(
            knowledge_graph, chunks, relevant_entities, self.document_threshold
        )
        
        logger.info(f"Found {len(relevant_chunks)} chunks above document threshold")
        
        # Step 3: Rank and select top-k results
        ranked_results = self._rank_results(
            relevant_entities, relevant_chunks, query_embedding
        )
        
        # Step 4: Return top-k results
        final_results = ranked_results[:self.top_k]
        
        results = {
            'query': query,
            'history': history,
            'query_embedding': query_embedding,
            'relevant_entities': relevant_entities,
            'relevant_chunks': relevant_chunks,
            'ranked_results': final_results,
            'thresholds': {
                'entity_threshold': self.entity_threshold,
                'document_threshold': self.document_threshold
            },
            'statistics': self._get_search_statistics(relevant_entities, relevant_chunks, final_results)
        }
        
        logger.info(f"Local search completed: returned {len(final_results)} results")
        return results
    
    def _combine_query_history(self, query: str, history: Optional[str]) -> str:
        """
        Combine query with conversation history.
        
        Args:
            query (str): Current query
            history (Optional[str]): Conversation history
            
        Returns:
            str: Combined query and history
        """
        if history:
            return f"{history}\n\n{query}"
        return query
    
    def _find_relevant_entities(self, 
                             knowledge_graph: nx.Graph,
                             query_embedding: np.ndarray,
                             threshold: float) -> List[Dict[str, Any]]:
        """
        Find entities with similarity above threshold.
        
        Args:
            knowledge_graph (nx.Graph): Knowledge graph
            query_embedding (np.ndarray): Query embedding
            threshold (float): Similarity threshold
            
        Returns:
            List[Dict[str, Any]]: Relevant entities
        """
        relevant_entities = []
        
        for node in knowledge_graph.nodes():
            node_data = knowledge_graph.nodes[node]
            
            # Get entity embedding if available
            if 'embedding' in node_data:
                entity_embedding = node_data['embedding']
            else:
                # Create embedding from entity text and type
                entity_text = f"{node} {node_data.get('type', '')}"
                entity_embedding = self.embedding_model.encode([entity_text])[0]
            
            # Calculate similarity
            similarity = cosine_similarity(
                query_embedding.reshape(1, -1),
                entity_embedding.reshape(1, -1)
            )[0][0]
            
            if similarity > threshold:
                relevant_entities.append({
                    'entity': node,
                    'similarity': similarity,
                    'type': node_data.get('type', 'UNKNOWN'),
                    'confidence': node_data.get('confidence', 0.0),
                    'mentions': node_data.get('mentions', 0)
                })
        
        # Sort by similarity
        relevant_entities.sort(key=lambda x: x['similarity'], reverse=True)
        
        return relevant_entities
    
    def _find_relevant_chunks(self,
                           knowledge_graph: nx.Graph,
                           chunks: List[Dict[str, Any]],
                           relevant_entities: List[Dict[str, Any]],
                           threshold: float) -> List[Dict[str, Any]]:
        """
        Find chunks related to relevant entities.
        
        Args:
            knowledge_graph (nx.Graph): Knowledge graph
            chunks (List[Dict[str, Any]]): Text chunks
            relevant_entities (List[Dict[str, Any]]): Relevant entities
            threshold (float): Similarity threshold
            
        Returns:
            List[Dict[str, Any]]: Relevant chunks
        """
        relevant_chunks = []
        entity_names = {ent['entity'] for ent in relevant_entities}
        
        for chunk in chunks:
            chunk_id = chunk['id']
            chunk_embedding = chunk['embedding']
            
            # Check if chunk contains any relevant entities
            chunk_entities = set()
            if 'entities' in chunk:
                chunk_entities = set(chunk['entities'])
            else:
                # Find entities connected to this chunk
                for node in knowledge_graph.nodes():
                    node_data = knowledge_graph.nodes[node]
                    chunk_ids = node_data.get('chunk_ids', [])
                    if chunk_id in chunk_ids and node in entity_names:
                        chunk_entities.add(node)
            
            if not chunk_entities:
                continue
            
            # Calculate similarity with each relevant entity
            max_entity_similarity = 0.0
            for entity in relevant_entities:
                if entity['entity'] in chunk_entities:
                    max_entity_similarity = max(max_entity_similarity, entity['similarity'])
            
            # Calculate chunk similarity with query
            query_embedding = relevant_entities[0]['embedding'] if relevant_entities else np.zeros(384)
            chunk_similarity = cosine_similarity(
                query_embedding.reshape(1, -1),
                chunk_embedding.reshape(1, -1)
            )[0][0]
            
            # Apply threshold: sim(g, v) > τ_d
            if max_entity_similarity > threshold:
                relevant_chunks.append({
                    'chunk_id': chunk_id,
                    'text': chunk['text'],
                    'similarity': chunk_similarity,
                    'entity_similarity': max_entity_similarity,
                    'entities': list(chunk_entities),
                    'token_count': chunk.get('token_count', 0)
                })
        
        # Sort by combined similarity
        relevant_chunks.sort(key=lambda x: x['similarity'] + x['entity_similarity'], reverse=True)
        
        return relevant_chunks
    
    def _rank_results(self,
                    relevant_entities: List[Dict[str, Any]],
                    relevant_chunks: List[Dict[str, Any]],
                    query_embedding: np.ndarray) -> List[Dict[str, Any]]:
        """
        Rank and combine entities and chunks.
        
        Args:
            relevant_entities (List[Dict[str, Any]]: Relevant entities
            relevant_chunks (List[Dict[str, Any]]: Relevant chunks
            query_embedding (np.ndarray): Query embedding
            
        Returns:
            List[Dict[str, Any]]: Ranked results
        """
        results = []
        
        # Create entity lookup
        entity_lookup = {ent['entity']: ent for ent in relevant_entities}
        
        # Score each chunk
        for chunk in relevant_chunks:
            # Combined score: chunk similarity + entity similarity + entity confidence
            entity_scores = []
            for entity_name in chunk['entities']:
                if entity_name in entity_lookup:
                    entity = entity_lookup[entity_name]
                    entity_score = entity['similarity'] * entity['confidence']
                    entity_scores.append(entity_score)
            
            avg_entity_score = np.mean(entity_scores) if entity_scores else 0.0
            
            # Final combined score
            final_score = (
                0.5 * chunk['similarity'] +
                0.3 * chunk['entity_similarity'] +
                0.2 * avg_entity_score
            )
            
            result = {
                'type': 'chunk',
                'content': chunk['text'],
                'chunk_id': chunk['chunk_id'],
                'score': final_score,
                'entities': chunk['entities'],
                'entity_details': [
                    entity_lookup[ent] for ent in chunk['entities'] if ent in entity_lookup
                ],
                'metadata': {
                    'token_count': chunk['token_count'],
                    'chunk_similarity': chunk['similarity'],
                    'entity_similarity': chunk['entity_similarity']
                }
            }
            results.append(result)
        
        # Sort by final score
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results
    
    def _get_search_statistics(self,
                           relevant_entities: List[Dict[str, Any]],
                           relevant_chunks: List[Dict[str, Any]],
                           final_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about the search results.
        
        Args:
            relevant_entities (List[Dict[str, Any]]: Relevant entities found
            relevant_chunks (List[Dict[str, Any]]: Relevant chunks found
            final_results (List[Dict[str, Any]]: Final ranked results
            
        Returns:
            Dict[str, Any]: Search statistics
        """
        entity_similarities = [ent['similarity'] for ent in relevant_entities]
        chunk_similarities = [chunk['similarity'] for chunk in relevant_chunks]
        final_scores = [result['score'] for result in final_results]
        
        stats = {
            'entities_found': len(relevant_entities),
            'chunks_found': len(relevant_chunks),
            'results_returned': len(final_results),
            'avg_entity_similarity': np.mean(entity_similarities) if entity_similarities else 0.0,
            'avg_chunk_similarity': np.mean(chunk_similarities) if chunk_similarities else 0.0,
            'avg_final_score': np.mean(final_scores) if final_scores else 0.0,
            'max_entity_similarity': max(entity_similarities) if entity_similarities else 0.0,
            'max_chunk_similarity': max(chunk_similarities) if chunk_similarities else 0.0,
            'max_final_score': max(final_scores) if final_scores else 0.0
        }
        
        return stats
    
    def update_thresholds(self, entity_threshold: float = None, document_threshold: float = None):
        """
        Update similarity thresholds.
        
        Args:
            entity_threshold (float): New entity similarity threshold τ_e
            document_threshold (float): New document similarity threshold τ_d
        """
        if entity_threshold is not None:
            self.entity_threshold = entity_threshold
        if document_threshold is not None:
            self.document_threshold = document_threshold
        
        logger.info(f"Updated thresholds: τ_e={self.entity_threshold}, τ_d={self.document_threshold}")
    
    def get_threshold_analysis(self, 
                           knowledge_graph: nx.Graph,
                           chunks: List[Dict[str, Any]],
                           test_queries: List[str]) -> Dict[str, Any]:
        """
        Analyze different threshold values on test queries.
        
        Args:
            knowledge_graph (nx.Graph): Knowledge graph
            chunks (List[Dict[str, Any]]): Text chunks
            test_queries (List[str]): Test queries for analysis
            
        Returns:
            Dict[str, Any]: Threshold analysis results
        """
        logger.info(f"Analyzing thresholds with {len(test_queries)} test queries")
        
        threshold_ranges = {
            'entity_threshold': [0.3, 0.4, 0.5, 0.6, 0.7],
            'document_threshold': [0.2, 0.3, 0.4, 0.5, 0.6]
        }
        
        analysis = {}
        
        for entity_thresh in threshold_ranges['entity_threshold']:
            for doc_thresh in threshold_ranges['document_threshold']:
                # Temporarily update thresholds
                original_entity_thresh = self.entity_threshold
                original_doc_thresh = self.document_threshold
                
                self.entity_threshold = entity_thresh
                self.document_threshold = doc_thresh
                
                # Test on all queries
                total_results = 0
                avg_score = 0.0
                
                for query in test_queries:
                    results = self.search(query, knowledge_graph, chunks)
                    total_results += len(results['ranked_results'])
                    if results['ranked_results']:
                        avg_score += np.mean([r['score'] for r in results['ranked_results']])
                
                # Restore original thresholds
                self.entity_threshold = original_entity_thresh
                self.document_threshold = original_doc_thresh
                
                # Store analysis
                key = f"τ_e={entity_thresh}, τ_d={doc_thresh}"
                analysis[key] = {
                    'entity_threshold': entity_thresh,
                    'document_threshold': doc_thresh,
                    'avg_results_per_query': total_results / len(test_queries),
                    'avg_score_per_query': avg_score / len(test_queries) if test_queries else 0.0
                }
        
        logger.info("Threshold analysis completed")
        return analysis
