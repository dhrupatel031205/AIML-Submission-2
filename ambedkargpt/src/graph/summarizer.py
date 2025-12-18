"""
Graph Summarizer for generating community summaries.

Implements LLM-based summarization of communities and entities
as described in Equation 3 of the SEMRAG paper.
"""

from typing import Dict, Any, List, Optional
import numpy as np
from loguru import logger


class GraphSummarizer:
    """
    Generates summaries for knowledge graph communities and entities.
    
    Uses LLM to create coherent summaries of communities and their
    constituent entities, following the SEMRAG approach.
    """
    
    def __init__(self, llm_client=None):
        """
        Initialize GraphSummarizer.
        
        Args:
            llm_client: LLM client for generating summaries
        """
        self.llm_client = llm_client
        logger.info("GraphSummarizer initialized")
    
    def generate_community_summaries(self, G, communities: List[List[str]], 
                               chunks: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Generate summaries for each community as per Equation 3 in SEMRAG.
        
        S(C_i) = LLM_summarize(⋃_{v∈V_i} s(v) ∪ ⋃_{(v_j,v_k)∈E_i} s(v_j,v_k))
        
        Args:
            G: Knowledge graph
            communities (List[List[str]]): List of communities
            chunks (List[Dict[str, Any]]): Original chunks for context
            
        Returns:
            List[Dict[str, Any]]: Community summaries
        """
        logger.info(f"Generating summaries for {len(communities)} communities")
        
        summaries = []
        
        for i, community in enumerate(communities):
            summary = self._generate_single_community_summary(G, community, chunks, i)
            summaries.append(summary)
        
        logger.info(f"Generated {len(summaries)} community summaries")
        return summaries
    
    def _generate_single_community_summary(self, G, community: List[str], 
                                     chunks: List[Dict[str, Any]] = None, 
                                     community_id: int = 0) -> Dict[str, Any]:
        """
        Generate summary for a single community.
        
        Args:
            G: Knowledge graph
            community (List[str]): Community nodes
            chunks (List[Dict[str, Any]]): Original chunks
            community_id (int): Community identifier
            
        Returns:
            Dict[str, Any]: Community summary
        """
        # Get entity summaries s(v) for all entities in community
        entity_summaries = self._get_entity_summaries(G, community)
        
        # Get relationship summaries s(v_j,v_k) for all relationships in community
        relationship_summaries = self._get_relationship_summaries(G, community)
        
        # Combine entity and relationship summaries
        combined_content = entity_summaries + relationship_summaries
        
        # Generate LLM summary
        if self.llm_client:
            llm_summary = self._generate_llm_summary(combined_content, community)
        else:
            llm_summary = self._generate_rule_based_summary(combined_content, community)
        
        # Create summary object
        summary = {
            'id': community_id,
            'community': community,
            'size': len(community),
            'entity_summaries': entity_summaries,
            'relationship_summaries': relationship_summaries,
            'llm_summary': llm_summary,
            'central_entities': self._get_central_entities(G, community),
            'entity_types': self._get_entity_types(G, community)
        }
        
        return summary
    
    def _get_entity_summaries(self, G, community: List[str]) -> List[str]:
        """
        Get summaries for all entities in a community.
        
        Args:
            G: Knowledge graph
            community (List[str]): Community nodes
            
        Returns:
            List[str]: Entity summaries
        """
        entity_summaries = []
        
        for entity in community:
            if G.has_node(entity):
                entity_data = G.nodes[entity]
                
                # Create entity summary s(v)
                entity_type = entity_data.get('type', 'UNKNOWN')
                mentions = entity_data.get('mentions', 1)
                confidence = entity_data.get('confidence', 0.0)
                
                summary = f"{entity} ({entity_type}): "
                summary += f"mentioned {mentions} times with confidence {confidence:.2f}"
                
                # Add context if available
                contexts = entity_data.get('contexts', [])
                if contexts:
                    summary += f". Context: {contexts[0][:100]}..."
                
                entity_summaries.append(summary)
        
        return entity_summaries
    
    def _get_relationship_summaries(self, G, community: List[str]) -> List[str]:
        """
        Get summaries for all relationships within a community.
        
        Args:
            G: Knowledge graph
            community (List[str]): Community nodes
            
        Returns:
            List[str]: Relationship summaries
        """
        relationship_summaries = []
        community_set = set(community)
        
        # Find all relationships within the community
        for u, v, data in G.edges(data=True):
            if u in community_set and v in community_set:
                if data.get('type') == 'relationship':
                    predicate = data.get('predicate', 'related to')
                    confidence = data.get('confidence', 0.0)
                    
                    summary = f"{u} {predicate} {v} (confidence: {confidence:.2f})"
                    relationship_summaries.append(summary)
        
        return relationship_summaries
    
    def _get_central_entities(self, G, community: List[str], top_k: int = 3) -> List[str]:
        """
        Get most central entities in a community.
        
        Args:
            G: Knowledge graph
            community (List[str]): Community nodes
            top_k (int): Number of top entities to return
            
        Returns:
            List[str]: Central entities
        """
        import networkx as nx
        
        # Create subgraph for community
        subgraph = G.subgraph(community)
        
        if subgraph.number_of_nodes() == 0:
            return []
        
        # Calculate centrality
        centrality = nx.betweenness_centrality(subgraph)
        
        # Sort by centrality and get top-k
        sorted_entities = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
        return [entity for entity, _ in sorted_entities[:top_k]]
    
    def _get_entity_types(self, G, community: List[str]) -> Dict[str, int]:
        """
        Get distribution of entity types in a community.
        
        Args:
            G: Knowledge graph
            community (List[str]): Community nodes
            
        Returns:
            Dict[str, int]: Entity type counts
        """
        type_counts = {}
        
        for entity in community:
            if G.has_node(entity):
                entity_type = G.nodes[entity].get('type', 'UNKNOWN')
                type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
        
        return type_counts
    
    def _generate_llm_summary(self, content: List[str], community: List[str]) -> str:
        """
        Generate LLM-based summary for community content.
        
        Args:
            content (List[str]): Combined entity and relationship summaries
            community (List[str]): Community entities
            
        Returns:
            str: LLM-generated summary
        """
        if not self.llm_client:
            return self._generate_rule_based_summary(content, community)
        
        # Create prompt for LLM
        prompt = self._create_summary_prompt(content, community)
        
        try:
            response = self.llm_client.generate(prompt, max_tokens=200)
            return response.strip()
        except Exception as e:
            logger.warning(f"LLM summary generation failed: {e}")
            return self._generate_rule_based_summary(content, community)
    
    def _create_summary_prompt(self, content: List[str], community: List[str]) -> str:
        """
        Create a prompt for community summarization.
        
        Args:
            content (List[str]): Entity and relationship information
            community (List[str]): Community entities
            
        Returns:
            str: Summary prompt
        """
        prompt = f"""You are analyzing a knowledge graph community about Dr. B.R. Ambedkar's works.

Community entities: {', '.join(community[:10])}
{'...' if len(community) > 10 else ''}

Entity and relationship information:
{chr(10).join(content[:20])}
{'...' if len(content) > 20 else ''}

Please provide a concise summary (2-3 sentences) of this community, focusing on:
1. The main theme or topic
2. Key entities and their relationships
3. How this relates to Dr. Ambedkar's work and philosophy

Summary:"""

        return prompt
    
    def _generate_rule_based_summary(self, content: List[str], community: List[str]) -> str:
        """
        Generate rule-based summary when LLM is not available.
        
        Args:
            content (List[str]): Entity and relationship summaries
            community (List[str]): Community entities
            
        Returns:
            str: Rule-based summary
        """
        if not content:
            return f"Community with {len(community)} entities"
        
        # Simple rule-based summarization
        entity_count = len(community)
        content_preview = " ".join(content[:3])
        
        summary = f"This community contains {entity_count} entities. "
        summary += f"Key information includes: {content_preview[:150]}..."
        
        return summary
    
    def generate_entity_summaries_for_chunks(self, chunks: List[Dict[str, Any]], 
                                      entities: List[Dict[str, Any]]) -> Dict[str, str]:
        """
        Generate summaries for entities based on their chunk contexts.
        
        Args:
            chunks (List[Dict[str, Any]]): Text chunks
            entities (List[Dict[str, Any]]: Extracted entities
            
        Returns:
            Dict[str, str]: Entity summaries
        """
        logger.info(f"Generating entity summaries for {len(entities)} entities")
        
        # Create chunk lookup
        chunk_dict = {chunk['id']: chunk for chunk in chunks}
        
        # Group entities by text
        entity_groups = {}
        for entity in entities:
            text = entity['text']
            if text not in entity_groups:
                entity_groups[text] = []
            entity_groups[text].append(entity)
        
        # Generate summaries
        summaries = {}
        for entity_text, entity_mentions in entity_groups.items():
            summary = self._generate_entity_summary(entity_text, entity_mentions, chunk_dict)
            summaries[entity_text] = summary
        
        logger.info(f"Generated {len(summaries)} entity summaries")
        return summaries
    
    def _generate_entity_summary(self, entity_text: str, mentions: List[Dict[str, Any]], 
                             chunk_dict: Dict[str, Any]) -> str:
        """
        Generate summary for a specific entity.
        
        Args:
            entity_text (str): Entity text
            mentions (List[Dict[str, Any]]): Entity mentions
            chunk_dict (Dict[str, Any]): Chunk lookup
            
        Returns:
            str: Entity summary
        """
        # Collect contexts from chunks
        contexts = []
        for mention in mentions:
            chunk_id = mention.get('chunk_id')
            if chunk_id in chunk_dict:
                chunk_text = chunk_dict[chunk_id]['text']
                contexts.append(chunk_text)
        
        # Create summary
        entity_type = mentions[0].get('label', 'UNKNOWN')
        mention_count = len(mentions)
        
        summary = f"{entity_text} ({entity_type}) "
        summary += f"appears {mention_count} times. "
        
        if contexts:
            # Use first context as representative
            summary += f"Context: {contexts[0][:200]}..."
        
        return summary
    
    def get_summary_statistics(self, summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about generated summaries.
        
        Args:
            summaries (List[Dict[str, Any]]): Community summaries
            
        Returns:
            Dict[str, Any]: Summary statistics
        """
        if not summaries:
            return {}
        
        community_sizes = [s['size'] for s in summaries]
        summary_lengths = [len(s['llm_summary']) for s in summaries]
        
        stats = {
            'total_communities': len(summaries),
            'avg_community_size': np.mean(community_sizes),
            'max_community_size': max(community_sizes),
            'min_community_size': min(community_sizes),
            'avg_summary_length': np.mean(summary_lengths),
            'max_summary_length': max(summary_lengths),
            'min_summary_length': min(summary_lengths)
        }
        
        return stats
