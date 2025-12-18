"""
Global Graph RAG Search implementing Equation 5 from SEMRAG paper.

D_retrieved = Top_k(⋃_{r ∈ R_Top-K(Q)} ⋃_{c_i ∈ C_r} 
(⋃_{p_j ∈ c_i} (p_j, score(p_j, Q))), score(p_j, Q))

Implements global search that retrieves top-K community reports and their
constituent points based on relevance and centrality.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from loguru import logger


class GlobalGraphSearch:
    """
    Implements Global Graph RAG Search as per Equation 5 in SEMRAG.
    
    Retrieves top-K community reports and their constituent points
    based on community relevance and point-level scoring.
    """
    
    def __init__(self,
                 embedding_model: str = "all-MiniLM-L6-v2",
                 top_k_communities: int = 3,
                 top_k_points: int = 5):
        """
        Initialize GlobalGraphSearch.
        
        Args:
            embedding_model (str): Sentence embedding model
            top_k_communities (int): Top-K communities to retrieve (R_Top-K(Q))
            top_k_points (int): Top-K points within communities
        """
        self.top_k_communities = top_k_communities
        self.top_k_points = top_k_points
        
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        logger.info(f"GlobalGraphSearch initialized with top_k_communities={top_k_communities}, top_k_points={top_k_points}")
    
    def search(self,
              query: str,
              knowledge_graph: nx.Graph,
              community_summaries: List[Dict[str, Any]],
              chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Perform global graph RAG search (Equation 5).
        
        D_retrieved = Top_k(⋃_{r ∈ R_Top-K(Q)} ⋃_{c_i ∈ C_r} 
        (⋃_{p_j ∈ c_i} (p_j, score(p_j, Q))), score(p_j, Q))
        
        Args:
            query (str): User query
            knowledge_graph (nx.Graph): Knowledge graph
            community_summaries (List[Dict[str, Any]]): Community summaries with embeddings
            chunks (List[Dict[str, Any]]): Original text chunks
            
        Returns:
            Dict[str, Any]: Search results with communities and points
        """
        logger.info(f"Performing global search for query: '{query[:50]}...'")
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])[0]
        
        # Step 1: Find top-K community reports relevant to query (R_Top-K(Q))
        relevant_communities = self._find_relevant_communities(
            community_summaries, query_embedding, self.top_k_communities
        )
        
        logger.info(f"Found {len(relevant_communities)} relevant communities")
        
        # Step 2: Extract chunks from those communities (⋃_{c_i ∈ C_r})
        community_chunks = self._extract_chunks_from_communities(
            relevant_communities, chunks
        )
        
        logger.info(f"Extracted {len(community_chunks)} chunks from relevant communities")
        
        # Step 3: Score each point within chunks and select top-K
        scored_points = self._score_points_within_communities(
            community_chunks, query_embedding
        )
        
        logger.info(f"Scored {len(scored_points)} points within communities")
        
        # Step 4: Return top-K points based on scores
        final_results = scored_points[:self.top_k_points]
        
        results = {
            'query': query,
            'query_embedding': query_embedding,
            'relevant_communities': relevant_communities,
            'community_chunks': community_chunks,
            'scored_points': scored_points,
            'ranked_results': final_results,
            'parameters': {
                'top_k_communities': self.top_k_communities,
                'top_k_points': self.top_k_points
            },
            'statistics': self._get_search_statistics(
                relevant_communities, community_chunks, final_results
            )
        }
        
        logger.info(f"Global search completed: returned {len(final_results)} results")
        return results
    
    def _find_relevant_communities(self,
                                community_summaries: List[Dict[str, Any]],
                                query_embedding: np.ndarray,
                                top_k: int) -> List[Dict[str, Any]]:
        """
        Find top-K communities relevant to query (R_Top-K(Q)).
        
        Args:
            community_summaries (List[Dict[str, Any]]): Community summaries
            query_embedding (np.ndarray): Query embedding
            top_k (int): Number of top communities to find
            
        Returns:
            List[Dict[str, Any]]: Relevant communities
        """
        community_scores = []
        
        for community in community_summaries:
            # Get community summary embedding
            if 'summary_embedding' in community:
                community_embedding = community['summary_embedding']
            elif 'llm_summary' in community:
                # Create embedding from LLM summary
                summary_text = community['llm_summary']
                community_embedding = self.embedding_model.encode([summary_text])[0]
            else:
                # Create embedding from community description
                description = community.get('description', '')
                community_embedding = self.embedding_model.encode([description])[0]
            
            # Calculate similarity with query
            similarity = cosine_similarity(
                query_embedding.reshape(1, -1),
                community_embedding.reshape(1, -1)
            )[0][0]
            
            # Calculate community centrality/importance
            centrality_score = self._calculate_community_centrality(community)
            
            # Combined score: similarity + centrality
            final_score = 0.7 * similarity + 0.3 * centrality_score
            
            community_scores.append({
                'community': community,
                'similarity': similarity,
                'centrality': centrality_score,
                'final_score': final_score,
                'community_id': community.get('id', -1),
                'size': community.get('size', 0)
            })
        
        # Sort by final score and get top-K
        community_scores.sort(key=lambda x: x['final_score'], reverse=True)
        relevant_communities = community_scores[:top_k]
        
        return relevant_communities
    
    def _calculate_community_centrality(self, community: Dict[str, Any]) -> float:
        """
        Calculate centrality/importance score for a community.
        
        Args:
            community (Dict[str, Any]): Community data
            
        Returns:
            float: Centrality score
        """
        # Factors for community importance
        size = community.get('size', 1)
        density = community.get('density', 0.0)
        central_entities = community.get('central_entities', [])
        
        # Normalize factors
        size_score = min(1.0, size / 20.0)  # Normalize to max 20 entities
        density_score = density  # Already normalized between 0 and 1
        centrality_score = min(1.0, len(central_entities) / 5.0)  # Normalize to max 5 central entities
        
        # Combined centrality
        final_centrality = (
            0.4 * size_score +
            0.3 * density_score +
            0.3 * centrality_score
        )
        
        return final_centrality
    
    def _extract_chunks_from_communities(self,
                                    relevant_communities: List[Dict[str, Any]],
                                    chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract chunks from relevant communities (⋃_{c_i ∈ C_r}).
        
        Args:
            relevant_communities (List[Dict[str, Any]]): Relevant communities
            chunks (List[Dict[str, Any]]): All chunks
            
        Returns:
            List[Dict[str, Any]]: Chunks from relevant communities
        """
        community_chunks = []
        chunk_lookup = {chunk['id']: chunk for chunk in chunks}
        
        for community_result in relevant_communities:
            community = community_result['community']
            community_nodes = set(community.get('nodes', []))
            community_id = community.get('id', -1)
            
            # Find chunks that contain entities from this community
            for chunk in chunks:
                chunk_id = chunk['id']
                
                # Check if chunk contains any community entities
                chunk_entities = set()
                if 'entities' in chunk:
                    chunk_entities = set(chunk['entities'])
                else:
                    # Find entities from chunk in community
                    for node in community_nodes:
                        node_data = chunk_lookup.get(chunk_id, {})
                        chunk_ids = node_data.get('chunk_ids', [])
                        if chunk_id in chunk_ids:
                            chunk_entities.add(node)
                
                if chunk_entities & community_nodes:  # Intersection is not empty
                    chunk_with_community = chunk.copy()
                    chunk_with_community.update({
                        'community_id': community_id,
                        'community_similarity': community_result['similarity'],
                        'community_centrality': community_result['centrality'],
                        'matched_entities': list(chunk_entities & community_nodes),
                        'community_size': len(community_nodes)
                    })
                    community_chunks.append(chunk_with_community)
        
        # Remove duplicates (chunks may belong to multiple communities)
        seen_chunks = set()
        unique_chunks = []
        for chunk in community_chunks:
            chunk_id = chunk['id']
            if chunk_id not in seen_chunks:
                seen_chunks.add(chunk_id)
                unique_chunks.append(chunk)
        
        return unique_chunks
    
    def _score_points_within_communities(self,
                                       community_chunks: List[Dict[str, Any]],
                                       query_embedding: np.ndarray) -> List[Dict[str, Any]]:
        """
        Score each point within communities (score(p_j, Q)).
        
        Args:
            community_chunks (List[Dict[str, Any]]): Chunks from relevant communities
            query_embedding (np.ndarray): Query embedding
            
        Returns:
            List[Dict[str, Any]]: Scored points
        """
        scored_points = []
        
        for chunk in community_chunks:
            chunk_embedding = chunk['embedding']
            
            # Calculate point similarity with query
            point_similarity = cosine_similarity(
                query_embedding.reshape(1, -1),
                chunk_embedding.reshape(1, -1)
            )[0][0]
            
            # Additional scoring factors
            community_relevance = chunk.get('community_similarity', 0.0)
            community_importance = chunk.get('community_centrality', 0.0)
            entity_match_count = len(chunk.get('matched_entities', []))
            
            # Combined point score
            point_score = (
                0.5 * point_similarity +
                0.2 * community_relevance +
                0.2 * community_importance +
                0.1 * min(1.0, entity_match_count / 5.0)
            )
            
            scored_point = {
                'type': 'point',
                'content': chunk['text'],
                'chunk_id': chunk['id'],
                'community_id': chunk.get('community_id'),
                'score': point_score,
                'point_similarity': point_similarity,
                'community_relevance': community_relevance,
                'community_importance': community_importance,
                'matched_entities': chunk.get('matched_entities', []),
                'entity_count': entity_match_count,
                'metadata': {
                    'token_count': chunk.get('token_count', 0),
                    'community_size': chunk.get('community_size', 0),
                    'community_similarity': community_relevance,
                    'community_centrality': community_importance
                }
            }
            scored_points.append(scored_point)
        
        # Sort by final score
        scored_points.sort(key=lambda x: x['score'], reverse=True)
        
        return scored_points
    
    def _get_search_statistics(self,
                           relevant_communities: List[Dict[str, Any]],
                           community_chunks: List[Dict[str, Any]],
                           final_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about search results.
        
        Args:
            relevant_communities (List[Dict[str, Any]]: Relevant communities found
            community_chunks (List[Dict[str, Any]]: Chunks from relevant communities
            final_results (List[Dict[str, Any]]: Final ranked results
            
        Returns:
            Dict[str, Any]: Search statistics
        """
        community_similarities = [comm['similarity'] for comm in relevant_communities]
        community_centralities = [comm['centrality'] for comm in relevant_communities]
        point_similarities = [point['point_similarity'] for point in final_results]
        final_scores = [result['score'] for result in final_results]
        
        stats = {
            'communities_found': len(relevant_communities),
            'chunks_found': len(community_chunks),
            'results_returned': len(final_results),
            'avg_community_similarity': np.mean(community_similarities) if community_similarities else 0.0,
            'avg_community_centrality': np.mean(community_centralities) if community_centralities else 0.0,
            'avg_point_similarity': np.mean(point_similarities) if point_similarities else 0.0,
            'avg_final_score': np.mean(final_scores) if final_scores else 0.0,
            'max_community_similarity': max(community_similarities) if community_similarities else 0.0,
            'max_community_centrality': max(community_centralities) if community_centralities else 0.0,
            'max_point_similarity': max(point_similarities) if point_similarities else 0.0,
            'max_final_score': max(final_scores) if final_scores else 0.0
        }
        
        return stats
    
    def update_parameters(self, top_k_communities: int = None, top_k_points: int = None):
        """
        Update search parameters.
        
        Args:
            top_k_communities (int): New top-K communities value
            top_k_points (int): New top-K points value
        """
        if top_k_communities is not None:
            self.top_k_communities = top_k_communities
        if top_k_points is not None:
            self.top_k_points = top_k_points
        
        logger.info(f"Updated parameters: top_k_communities={self.top_k_communities}, top_k_points={self.top_k_points}")
    
    def get_parameter_analysis(self,
                            knowledge_graph: nx.Graph,
                            community_summaries: List[Dict[str, Any]],
                            chunks: List[Dict[str, Any]],
                            test_queries: List[str]) -> Dict[str, Any]:
        """
        Analyze different parameter values on test queries.
        
        Args:
            knowledge_graph (nx.Graph): Knowledge graph
            community_summaries (List[Dict[str, Any]]): Community summaries
            chunks (List[Dict[str, Any]]): Text chunks
            test_queries (List[str]): Test queries for analysis
            
        Returns:
            Dict[str, Any]: Parameter analysis results
        """
        logger.info(f"Analyzing parameters with {len(test_queries)} test queries")
        
        parameter_ranges = {
            'top_k_communities': [1, 2, 3, 5, 7],
            'top_k_points': [3, 5, 7, 10, 15]
        }
        
        analysis = {}
        
        for top_k_comm in parameter_ranges['top_k_communities']:
            for top_k_pts in parameter_ranges['top_k_points']:
                # Temporarily update parameters
                original_comm_k = self.top_k_communities
                original_pts_k = self.top_k_points
                
                self.top_k_communities = top_k_comm
                self.top_k_points = top_k_pts
                
                # Test on all queries
                total_results = 0
                avg_score = 0.0
                
                for query in test_queries:
                    results = self.search(query, knowledge_graph, community_summaries, chunks)
                    total_results += len(results['ranked_results'])
                    if results['ranked_results']:
                        avg_score += np.mean([r['score'] for r in results['ranked_results']])
                
                # Restore original parameters
                self.top_k_communities = original_comm_k
                self.top_k_points = original_pts_k
                
                # Store analysis
                key = f"top_k_comm={top_k_comm}, top_k_pts={top_k_pts}"
                analysis[key] = {
                    'top_k_communities': top_k_comm,
                    'top_k_points': top_k_pts,
                    'avg_results_per_query': total_results / len(test_queries),
                    'avg_score_per_query': avg_score / len(test_queries) if test_queries else 0.0
                }
        
        logger.info("Parameter analysis completed")
        return analysis
