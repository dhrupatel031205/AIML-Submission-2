"""
Graph Builder for constructing knowledge graphs from entities and relationships.

Builds NetworkX graphs with entities as nodes and relationships as edges,
following the SEMRAG paper's approach to knowledge graph construction.
"""

import pickle
from typing import List, Dict, Any, Tuple, Optional
import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from loguru import logger


class GraphBuilder:
    """
    Builds knowledge graphs from extracted entities and relationships.
    
    Creates NetworkX graphs where entities are nodes and relationships are edges,
    with support for entity embeddings and similarity-based edge weights.
    """
    
    def __init__(self, entity_similarity_threshold: float = 0.7):
        """
        Initialize GraphBuilder.
        
        Args:
            entity_similarity_threshold (float): Threshold for entity similarity edges
        """
        self.entity_similarity_threshold = entity_similarity_threshold
        logger.info("GraphBuilder initialized")
    
    def build_graph(self, entities: List[Dict[str, Any]], 
                  relationships: List[Dict[str, Any]],
                  chunks: List[Dict[str, Any]] = None) -> nx.Graph:
        """
        Build a knowledge graph from entities and relationships.
        
        Args:
            entities (List[Dict[str, Any]]): List of extracted entities
            relationships (List[Dict[str, Any]]): List of extracted relationships
            chunks (List[Dict[str, Any]]): Original chunks for context
            
        Returns:
            nx.Graph: Constructed knowledge graph
        """
        logger.info(f"Building graph with {len(entities)} entities and {len(relationships)} relationships")
        
        # Create directed graph
        G = nx.DiGraph()
        
        # Add entity nodes
        self._add_entity_nodes(G, entities, chunks)
        
        # Add relationship edges
        self._add_relationship_edges(G, relationships)
        
        # Add similarity edges between entities
        self._add_similarity_edges(G, entities)
        
        # Add graph metadata
        G.graph['metadata'] = {
            'total_entities': len(entities),
            'total_relationships': len(relationships),
            'entity_similarity_threshold': self.entity_similarity_threshold
        }
        
        logger.info(f"Graph built successfully: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        
        return G
    
    def _add_entity_nodes(self, G: nx.Graph, entities: List[Dict[str, Any]], 
                         chunks: List[Dict[str, Any]] = None):
        """Add entity nodes to the graph."""
        entity_dict = {}
        
        # Group entities by text (handle multiple mentions)
        for ent in entities:
            text = ent['text'].lower()
            if text not in entity_dict:
                entity_dict[text] = {
                    'text': ent['text'],
                    'label': ent['label'],
                    'mentions': [],
                    'contexts': [],
                    'confidence': []
                }
            
            entity_dict[text]['mentions'].append(ent)
            entity_dict[text]['contexts'].append(ent['context'])
            entity_dict[text]['confidence'].append(ent['confidence'])
        
        # Add nodes to graph
        for text, entity_data in entity_dict.items():
            # Calculate aggregate confidence
            avg_confidence = np.mean(entity_data['confidence'])
            
            # Create node attributes
            node_attrs = {
                'type': entity_data['label'],
                'text': entity_data['text'],
                'mentions': len(entity_data['mentions']),
                'contexts': entity_data['contexts'],
                'confidence': avg_confidence,
                'chunk_ids': list(set([m['chunk_id'] for m in entity_data['mentions']]))
            }
            
            G.add_node(entity_data['text'], **node_attrs)
    
    def _add_relationship_edges(self, G: nx.Graph, relationships: List[Dict[str, Any]]):
        """Add relationship edges to the graph."""
        for rel in relationships:
            subject = rel['subject']
            obj = rel['object']
            
            # Only add edge if both nodes exist
            if G.has_node(subject) and G.has_node(obj):
                edge_attrs = {
                    'predicate': rel['predicate'],
                    'confidence': rel['confidence'],
                    'chunk_id': rel['chunk_id'],
                    'type': 'relationship'
                }
                
                # Handle multiple edges between same nodes
                if G.has_edge(subject, obj):
                    # Combine with existing edge
                    existing_edge = G[subject][obj]
                    if isinstance(existing_edge, dict):
                        # Convert to list if single edge
                        G[subject][obj] = [existing_edge]
                    
                    G[subject][obj].append(edge_attrs)
                else:
                    G.add_edge(subject, obj, **edge_attrs)
    
    def _add_similarity_edges(self, G: nx.Graph, entities: List[Dict[str, Any]]):
        """Add similarity edges between entities of the same type."""
        # Group entities by type
        entities_by_type = {}
        for ent in entities:
            label = ent['label']
            if label not in entities_by_type:
                entities_by_type[label] = []
            entities_by_type[label].append(ent)
        
        # Add similarity edges within each entity type
        for entity_type, type_entities in entities_by_type.items():
            if len(type_entities) < 2:
                continue
            
            # Create embeddings for entities of this type
            entity_texts = list(set([ent['text'].lower() for ent in type_entities]))
            
            # Simple similarity based on text overlap (can be enhanced with embeddings)
            for i, text1 in enumerate(entity_texts):
                for j, text2 in enumerate(entity_texts[i+1:], i+1):
                    similarity = self._calculate_text_similarity(text1, text2)
                    
                    if similarity >= self.entity_similarity_threshold:
                        # Find original entity texts
                        orig_text1 = next(ent['text'] for ent in type_entities if ent['text'].lower() == text1)
                        orig_text2 = next(ent['text'] for ent in type_entities if ent['text'].lower() == text2)
                        
                        if G.has_node(orig_text1) and G.has_node(orig_text2):
                            edge_attrs = {
                                'type': 'similarity',
                                'similarity': similarity,
                                'entity_type': entity_type
                            }
                            
                            if not G.has_edge(orig_text1, orig_text2):
                                G.add_edge(orig_text1, orig_text2, **edge_attrs)
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate similarity between two entity texts.
        
        Args:
            text1 (str): First entity text
            text2 (str): Second entity text
            
        Returns:
            float: Similarity score between 0 and 1
        """
        # Simple Jaccard similarity on word sets
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        if len(union) == 0:
            return 0.0
        
        return len(intersection) / len(union)
    
    def add_chunk_embeddings(self, G: nx.Graph, chunks: List[Dict[str, Any]]):
        """
        Add chunk embeddings to connected entities.
        
        Args:
            G (nx.Graph): Knowledge graph
            chunks (List[Dict[str, Any]]): List of chunks with embeddings
        """
        chunk_dict = {chunk['id']: chunk for chunk in chunks}
        
        for node in G.nodes():
            node_data = G.nodes[node]
            chunk_ids = node_data.get('chunk_ids', [])
            
            # Collect embeddings from connected chunks
            chunk_embeddings = []
            for chunk_id in chunk_ids:
                if chunk_id in chunk_dict and 'embedding' in chunk_dict[chunk_id]:
                    chunk_embeddings.append(chunk_dict[chunk_id]['embedding'])
            
            if chunk_embeddings:
                # Average the embeddings
                avg_embedding = np.mean(chunk_embeddings, axis=0)
                G.nodes[node]['embedding'] = avg_embedding
    
    def get_graph_statistics(self, G: nx.Graph) -> Dict[str, Any]:
        """
        Get statistics about the constructed graph.
        
        Args:
            G (nx.Graph): Knowledge graph
            
        Returns:
            Dict[str, Any]: Graph statistics
        """
        stats = {
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'density': nx.density(G),
            'is_connected': nx.is_connected(G.to_undirected()),
            'node_types': {},
            'edge_types': {}
        }
        
        # Node type distribution
        for node in G.nodes():
            node_type = G.nodes[node].get('type', 'UNKNOWN')
            stats['node_types'][node_type] = stats['node_types'].get(node_type, 0) + 1
        
        # Edge type distribution
        for u, v, data in G.edges(data=True):
            edge_type = data.get('type', 'UNKNOWN')
            stats['edge_types'][edge_type] = stats['edge_types'].get(edge_type, 0) + 1
        
        # Additional graph metrics
        if G.number_of_nodes() > 0:
            stats['avg_degree'] = sum(dict(G.degree()).values()) / G.number_of_nodes()
            stats['clustering_coefficient'] = nx.average_clustering(G.to_undirected())
        
        return stats
    
    def save_graph(self, G: nx.Graph, filepath: str):
        """
        Save graph to file.
        
        Args:
            G (nx.Graph): Knowledge graph to save
            filepath (str): Path to save the graph
        """
        logger.info(f"Saving graph to {filepath}")
        
        # Convert node and edge data to be JSON serializable
        G_serializable = self._make_graph_serializable(G)
        
        with open(filepath, 'wb') as f:
            pickle.dump(G_serializable, f)
        
        logger.info("Graph saved successfully")
    
    def load_graph(self, filepath: str) -> nx.Graph:
        """
        Load graph from file.
        
        Args:
            filepath (str): Path to the graph file
            
        Returns:
            nx.Graph: Loaded knowledge graph
        """
        logger.info(f"Loading graph from {filepath}")
        
        with open(filepath, 'rb') as f:
            G = pickle.load(f)
        
        # Convert numpy arrays back
        G = self._make_graph_deserializable(G)
        
        logger.info(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G
    
    def _make_graph_serializable(self, G: nx.Graph) -> nx.Graph:
        """Convert graph data to JSON serializable format."""
        G_serializable = G.copy()
        
        # Convert numpy arrays to lists in node attributes
        for node in G_serializable.nodes():
            node_data = G_serializable.nodes[node]
            for key, value in node_data.items():
                if isinstance(value, np.ndarray):
                    node_data[key] = value.tolist()
        
        return G_serializable
    
    def _make_graph_deserializable(self, G: nx.Graph) -> nx.Graph:
        """Convert serialized graph data back to original format."""
        # Convert lists back to numpy arrays in node attributes
        for node in G.nodes():
            node_data = G.nodes[node]
            for key, value in node_data.items():
                if isinstance(value, list) and key == 'embedding':
                    node_data[key] = np.array(value)
        
        return G
