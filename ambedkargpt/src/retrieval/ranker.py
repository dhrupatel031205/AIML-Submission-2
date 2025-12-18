"""
Content Ranker for reranking search results.

Implements various ranking strategies to improve retrieval
quality and relevance for SEMRAG system.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from loguru import logger


class ContentRanker:
    """
    Reranks search results using various strategies.
    
    Implements multiple ranking approaches to improve the quality
    and relevance of retrieved content for better answers.
    """
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize ContentRanker.
        
        Args:
            embedding_model (str): Sentence embedding model
        """
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        logger.info("ContentRanker initialized")
    
    def rank_results(self,
                   query: str,
                   results: List[Dict[str, Any]],
                   strategy: str = "combined",
                   top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Rank search results using specified strategy.
        
        Args:
            query (str): Original query
            results (List[Dict[str, Any]]): Search results to rank
            strategy (str): Ranking strategy ("combined", "similarity", "diversity", "recency")
            top_k (int): Number of top results to return
            
        Returns:
            List[Dict[str, Any]]: Ranked results
        """
        logger.info(f"Ranking {len(results)} results using strategy: {strategy}")
        
        if strategy == "combined":
            ranked = self._combined_ranking(query, results)
        elif strategy == "similarity":
            ranked = self._similarity_ranking(query, results)
        elif strategy == "diversity":
            ranked = self._diversity_ranking(query, results)
        elif strategy == "recency":
            ranked = self._recency_ranking(query, results)
        elif strategy == "entity_coverage":
            ranked = self._entity_coverage_ranking(query, results)
        else:
            logger.warning(f"Unknown ranking strategy: {strategy}, using combined")
            ranked = self._combined_ranking(query, results)
        
        # Return top-k results
        final_results = ranked[:top_k]
        
        logger.info(f"Ranked results: returned top {len(final_results)}")
        return final_results
    
    def _combined_ranking(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Combined ranking using multiple factors.
        
        Args:
            query (str): Original query
            results (List[Dict[str, Any]]): Search results
            
        Returns:
            List[Dict[str, Any]]: Combined ranked results
        """
        query_embedding = self.embedding_model.encode([query])[0]
        
        for result in results:
            # Get content embedding
            content = result.get('content', '')
            content_embedding = self.embedding_model.encode([content])[0]
            
            # Calculate various scores
            similarity_score = self._calculate_similarity(query_embedding, content_embedding)
            diversity_score = self._calculate_diversity(result, results)
            entity_score = self._calculate_entity_score(result)
            length_score = self._calculate_length_score(result)
            
            # Combined weighted score
            final_score = (
                0.4 * similarity_score +
                0.2 * diversity_score +
                0.2 * entity_score +
                0.1 * length_score
            )
            
            result['ranking_scores'] = {
                'similarity': similarity_score,
                'diversity': diversity_score,
                'entity_score': entity_score,
                'length_score': length_score,
                'final_score': final_score
            }
            result['final_ranking_score'] = final_score
        
        # Sort by final score
        ranked_results = sorted(results, key=lambda x: x['final_ranking_score'], reverse=True)
        return ranked_results
    
    def _similarity_ranking(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank results purely by similarity to query.
        
        Args:
            query (str): Original query
            results (List[Dict[str, Any]]): Search results
            
        Returns:
            List[Dict[str, Any]]: Similarity ranked results
        """
        query_embedding = self.embedding_model.encode([query])[0]
        
        for result in results:
            content = result.get('content', '')
            content_embedding = self.embedding_model.encode([content])[0]
            
            similarity = self._calculate_similarity(query_embedding, content_embedding)
            result['final_ranking_score'] = similarity
            result['ranking_scores'] = {'similarity': similarity}
        
        ranked_results = sorted(results, key=lambda x: x['final_ranking_score'], reverse=True)
        return ranked_results
    
    def _diversity_ranking(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank results to promote diversity.
        
        Args:
            query (str): Original query
            results (List[Dict[str, Any]]): Search results
            
        Returns:
            List[Dict[str, Any]]: Diversity ranked results
        """
        query_embedding = self.embedding_model.encode([query])[0]
        
        # Calculate pairwise similarities between all results
        content_embeddings = []
        for result in results:
            content = result.get('content', '')
            embedding = self.embedding_model.encode([content])[0]
            content_embeddings.append(embedding)
        
        for i, result in enumerate(results):
            content_embedding = content_embeddings[i]
            
            # Calculate similarity with query
            similarity_score = self._calculate_similarity(query_embedding, content_embedding)
            
            # Calculate diversity (average dissimilarity with other results)
            diversities = []
            for j, other_embedding in enumerate(content_embeddings):
                if i != j:
                    diversity = 1.0 - self._calculate_similarity(content_embedding, other_embedding)
                    diversities.append(diversity)
            
            diversity_score = np.mean(diversities) if diversities else 0.0
            
            # Combined score: balance similarity and diversity
            final_score = 0.6 * similarity_score + 0.4 * diversity_score
            
            result['final_ranking_score'] = final_score
            result['ranking_scores'] = {
                'similarity': similarity_score,
                'diversity': diversity_score,
                'final_score': final_score
            }
        
        ranked_results = sorted(results, key=lambda x: x['final_ranking_score'], reverse=True)
        return ranked_results
    
    def _recency_ranking(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank results with recency bias (if timestamp available).
        
        Args:
            query (str): Original query
            results (List[Dict[str, Any]]): Search results
            
        Returns:
            List[Dict[str, Any]]: Recency ranked results
        """
        query_embedding = self.embedding_model.encode([query])[0]
        
        # Find timestamp range for normalization
        timestamps = []
        for result in results:
            timestamp = result.get('timestamp')
            if timestamp:
                timestamps.append(timestamp)
        
        if timestamps:
            min_timestamp = min(timestamps)
            max_timestamp = max(timestamps)
            time_range = max_timestamp - min_timestamp
        
        for result in results:
            content = result.get('content', '')
            content_embedding = self.embedding_model.encode([content])[0]
            
            # Calculate similarity
            similarity_score = self._calculate_similarity(query_embedding, content_embedding)
            
            # Calculate recency score
            timestamp = result.get('timestamp')
            if timestamp and time_range > 0:
                recency_score = (timestamp - min_timestamp) / time_range
            else:
                recency_score = 0.5  # Neutral if no timestamp
            
            # Combined score
            final_score = 0.7 * similarity_score + 0.3 * recency_score
            
            result['final_ranking_score'] = final_score
            result['ranking_scores'] = {
                'similarity': similarity_score,
                'recency': recency_score,
                'final_score': final_score
            }
        
        ranked_results = sorted(results, key=lambda x: x['final_ranking_score'], reverse=True)
        return ranked_results
    
    def _entity_coverage_ranking(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank results based on entity coverage and relevance.
        
        Args:
            query (str): Original query
            results (List[Dict[str, Any]]): Search results
            
        Returns:
            List[Dict[str, Any]]: Entity coverage ranked results
        """
        query_embedding = self.embedding_model.encode([query])[0]
        
        # Extract entities from query (simple approach)
        query_entities = self._extract_query_entities(query)
        
        for result in results:
            content = result.get('content', '')
            content_embedding = self.embedding_model.encode([content])[0]
            
            # Calculate similarity
            similarity_score = self._calculate_similarity(query_embedding, content_embedding)
            
            # Calculate entity coverage
            result_entities = result.get('entities', [])
            if result_entities and query_entities:
                coverage = len(set(result_entities) & set(query_entities)) / len(query_entities)
            else:
                coverage = 0.0
            
            # Calculate entity density
            entity_density = len(result_entities) / max(1, len(content.split()))
            
            # Combined score
            final_score = (
                0.5 * similarity_score +
                0.3 * coverage +
                0.2 * entity_density
            )
            
            result['final_ranking_score'] = final_score
            result['ranking_scores'] = {
                'similarity': similarity_score,
                'entity_coverage': coverage,
                'entity_density': entity_density,
                'final_score': final_score
            }
        
        ranked_results = sorted(results, key=lambda x: x['final_ranking_score'], reverse=True)
        return ranked_results
    
    def _calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1 (np.ndarray): First embedding
            embedding2 (np.ndarray): Second embedding
            
        Returns:
            float: Cosine similarity
        """
        similarity = cosine_similarity(
            embedding1.reshape(1, -1),
            embedding2.reshape(1, -1)
        )[0][0]
        return similarity
    
    def _calculate_diversity(self, result: Dict[str, Any], all_results: List[Dict[str, Any]]) -> float:
        """
        Calculate diversity score for a result.
        
        Args:
            result (Dict[str, Any]): Result to calculate diversity for
            all_results (List[Dict[str, Any]]: All results for comparison
            
        Returns:
            float: Diversity score
        """
        if len(all_results) <= 1:
            return 0.0
        
        # Calculate average dissimilarity with other results
        result_embedding = self.embedding_model.encode([result.get('content', '')])[0]
        
        diversities = []
        for other_result in all_results:
            if other_result != result:
                other_embedding = self.embedding_model.encode([other_result.get('content', '')])[0]
                similarity = self._calculate_similarity(result_embedding, other_embedding)
                diversity = 1.0 - similarity
                diversities.append(diversity)
        
        return np.mean(diversities) if diversities else 0.0
    
    def _calculate_entity_score(self, result: Dict[str, Any]) -> float:
        """
        Calculate entity-based score for a result.
        
        Args:
            result (Dict[str, Any]): Result to score
            
        Returns:
            float: Entity score
        """
        entities = result.get('entities', [])
        entity_details = result.get('entity_details', [])
        
        # Score based on number and quality of entities
        entity_count_score = min(1.0, len(entities) / 10.0)  # Normalize to max 10 entities
        
        entity_quality_score = 0.0
        if entity_details:
            confidences = [ent.get('confidence', 0.0) for ent in entity_details]
            entity_quality_score = np.mean(confidences) if confidences else 0.0
        
        return 0.7 * entity_count_score + 0.3 * entity_quality_score
    
    def _calculate_length_score(self, result: Dict[str, Any]) -> float:
        """
        Calculate length-based score for a result.
        
        Args:
            result (Dict[str, Any]): Result to score
            
        Returns:
            float: Length score
        """
        content = result.get('content', '')
        word_count = len(content.split())
        
        # Optimal length is around 50-100 words
        if word_count < 20:
            return 0.3  # Too short
        elif word_count < 50:
            return 0.5 + (word_count - 20) / 60  # Increasing
        elif word_count <= 100:
            return 1.0  # Optimal
        elif word_count <= 200:
            return 1.0 - (word_count - 100) / 200  # Decreasing
        else:
            return 0.5  # Too long
    
    def _extract_query_entities(self, query: str) -> List[str]:
        """
        Extract potential entities from query using simple heuristics.
        
        Args:
            query (str): User query
            
        Returns:
            List[str]: Potential entities
        """
        # Simple entity extraction - capitalized words and proper nouns
        import re
        
        # Find capitalized words (potential entities)
        capitalized_words = re.findall(r'\b[A-Z][a-z]+\b', query)
        
        # Find quoted phrases
        quoted_phrases = re.findall(r'"([^"]+)"', query)
        
        entities = list(set(capitalized_words + quoted_phrases))
        return entities
    
    def get_ranking_statistics(self, ranked_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about ranking results.
        
        Args:
            ranked_results (List[Dict[str, Any]]: Ranked results
            
        Returns:
            Dict[str, Any]: Ranking statistics
        """
        if not ranked_results:
            return {}
        
        scores = [result.get('final_ranking_score', 0.0) for result in ranked_results]
        similarity_scores = []
        diversity_scores = []
        entity_scores = []
        
        for result in ranked_results:
            ranking_scores = result.get('ranking_scores', {})
            similarity_scores.append(ranking_scores.get('similarity', 0.0))
            diversity_scores.append(ranking_scores.get('diversity', 0.0))
            entity_scores.append(ranking_scores.get('entity_score', 0.0))
        
        stats = {
            'total_results': len(ranked_results),
            'avg_final_score': np.mean(scores),
            'max_final_score': max(scores),
            'min_final_score': min(scores),
            'avg_similarity': np.mean(similarity_scores),
            'avg_diversity': np.mean(diversity_scores),
            'avg_entity_score': np.mean(entity_scores),
            'score_distribution': {
                'high': len([s for s in scores if s > 0.7]),
                'medium': len([s for s in scores if 0.4 <= s <= 0.7]),
                'low': len([s for s in scores if s < 0.4])
            }
        }
        
        return stats
