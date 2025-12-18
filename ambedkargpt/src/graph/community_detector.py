"""
Community Detector for knowledge graph analysis.

Implements community detection algorithms (Leiden/Louvain) to group
related entities as described in the SEMRAG paper.
"""

from typing import Dict, Any, List, Tuple
import networkx as nx
import numpy as np
from loguru import logger

try:
    import community as community_louvain
    LOUVAIN_AVAILABLE = True
except ImportError:
    LOUVAIN_AVAILABLE = False
    logger.warning("python-louvain not available. Install with: pip install python-louvain")

try:
    import leidenalg
    LOUEN_AVAILABLE = True
except ImportError:
    LOUEN_AVAILABLE = False
    logger.warning("leidenalg not available. Install with: pip install leidenalg")


class CommunityDetector:
    """
    Detects communities in knowledge graphs using various algorithms.
    
    Supports both Louvain and Leiden algorithms for community detection,
    which helps group related entities for better retrieval.
    """
    
    def __init__(self, algorithm: str = "leiden", resolution: float = 1.0):
        """
        Initialize CommunityDetector.
        
        Args:
            algorithm (str): Community detection algorithm ("louvain" or "leiden")
            resolution (float): Resolution parameter for community detection
        """
        self.algorithm = algorithm.lower()
        self.resolution = resolution
        
        # Check algorithm availability
        if self.algorithm == "louvain" and not LOUVAIN_AVAILABLE:
            logger.error("Louvain algorithm not available. Install python-louvain")
            raise ImportError("python-louvain not installed")
        elif self.algorithm == "leiden" and not LOUEN_AVAILABLE:
            logger.error("Leiden algorithm not available. Install leidenalg")
            raise ImportError("leidenalg not installed")
        
        logger.info(f"CommunityDetector initialized with {self.algorithm} algorithm (resolution={resolution})")
    
    def detect_communities(self, G: nx.Graph) -> Dict[str, Any]:
        """
        Detect communities in the knowledge graph.
        
        Args:
            G (nx.Graph): Knowledge graph
            
        Returns:
            Dict[str, Any]: Community detection results
        """
        logger.info(f"Detecting communities using {self.algorithm} algorithm")
        
        if self.algorithm == "louvain":
            communities = self._detect_louvain_communities(G)
        elif self.algorithm == "leiden":
            communities = self._detect_leiden_communities(G)
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        
        # Create community summary
        community_summary = self._create_community_summary(G, communities)
        
        results = {
            'communities': communities,
            'summary': community_summary,
            'algorithm': self.algorithm,
            'resolution': self.resolution,
            'num_communities': len(communities),
            'modularity': self._calculate_modularity(G, communities)
        }
        
        logger.info(f"Detected {len(communities)} communities with modularity {results['modularity']:.3f}")
        
        return results
    
    def _detect_louvain_communities(self, G: nx.Graph) -> List[List[str]]:
        """Detect communities using Louvain algorithm."""
        # Convert to igraph for better performance
        import igraph as ig
        
        # Convert NetworkX to igraph
        nodes = list(G.nodes())
        node_mapping = {node: i for i, node in enumerate(nodes)}
        
        edges = []
        for u, v in G.edges():
            edges.append((node_mapping[u], node_mapping[v]))
        
        g_ig = ig.Graph(len(nodes), edges)
        g_ig.vs["name"] = nodes
        
        # Run Louvain algorithm
        partition = g_ig.community_multilevel(resolution=self.resolution)
        
        # Convert back to node lists
        communities = []
        for community in partition:
            community_nodes = [nodes[i] for i in community]
            communities.append(community_nodes)
        
        return communities
    
    def _detect_leiden_communities(self, G: nx.Graph) -> List[List[str]]:
        """Detect communities using Leiden algorithm."""
        import igraph as ig
        
        # Convert NetworkX to igraph
        nodes = list(G.nodes())
        node_mapping = {node: i for i, node in enumerate(nodes)}
        
        edges = []
        for u, v in G.edges():
            edges.append((node_mapping[u], node_mapping[v]))
        
        g_ig = ig.Graph(len(nodes), edges)
        g_ig.vs["name"] = nodes
        
        # Run Leiden algorithm
        partition = g_ig.community_leiden(resolution_parameter=self.resolution)
        
        # Convert back to node lists
        communities = []
        for community in partition:
            community_nodes = [nodes[i] for i in community]
            communities.append(community_nodes)
        
        return communities
    
    def _create_community_summary(self, G: nx.Graph, communities: List[List[str]]) -> List[Dict[str, Any]]:
        """
        Create summary for each community.
        
        Args:
            G (nx.Graph): Knowledge graph
            communities (List[List[str]]): List of communities
            
        Returns:
            List[Dict[str, Any]]: Community summaries
        """
        summaries = []
        
        for i, community in enumerate(communities):
            # Create subgraph for this community
            subgraph = G.subgraph(community)
            
            # Calculate community metrics
            summary = {
                'id': i,
                'nodes': community,
                'size': len(community),
                'density': nx.density(subgraph),
                'node_types': self._get_node_type_distribution(subgraph),
                'central_nodes': self._get_central_nodes(subgraph),
                'description': self._generate_community_description(subgraph, community)
            }
            summaries.append(summary)
        
        return summaries
    
    def _get_node_type_distribution(self, subgraph: nx.Graph) -> Dict[str, int]:
        """Get distribution of node types in a subgraph."""
        type_counts = {}
        for node in subgraph.nodes():
            node_type = subgraph.nodes[node].get('type', 'UNKNOWN')
            type_counts[node_type] = type_counts.get(node_type, 0) + 1
        return type_counts
    
    def _get_central_nodes(self, subgraph: nx.Graph, top_k: int = 3) -> List[str]:
        """Get most central nodes in a subgraph."""
        if subgraph.number_of_nodes() == 0:
            return []
        
        # Calculate betweenness centrality
        centrality = nx.betweenness_centrality(subgraph)
        
        # Sort by centrality and get top-k
        sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
        return [node for node, _ in sorted_nodes[:top_k]]
    
    def _generate_community_description(self, subgraph: nx.Graph, community: List[str]) -> str:
        """Generate a textual description of the community."""
        if len(community) == 0:
            return "Empty community"
        
        # Get node types and central entities
        node_types = self._get_node_type_distribution(subgraph)
        central_nodes = self._get_central_nodes(subgraph, top_k=2)
        
        # Create description
        type_desc = ", ".join([f"{count} {node_type.lower()}" for node_type, count in node_types.items()])
        central_desc = ", ".join(central_nodes) if central_nodes else "none"
        
        description = f"Community with {len(community)} entities: {type_desc}. "
        description += f"Central entities: {central_desc}."
        
        return description
    
    def _calculate_modularity(self, G: nx.Graph, communities: List[List[str]]) -> float:
        """
        Calculate modularity of community partition.
        
        Args:
            G (nx.Graph): Knowledge graph
            communities (List[List[str]]): Community partition
            
        Returns:
            float: Modularity score
        """
        import igraph as ig
        
        # Convert to igraph for modularity calculation
        nodes = list(G.nodes())
        node_mapping = {node: i for i, node in enumerate(nodes)}
        
        edges = []
        for u, v in G.edges():
            edges.append((node_mapping[u], node_mapping[v]))
        
        g_ig = ig.Graph(len(nodes), edges)
        
        # Convert communities to igraph format
        membership = [0] * len(nodes)
        for i, community in enumerate(communities):
            for node in community:
                membership[node_mapping[node]] = i
        
        # Calculate modularity
        modularity = g_ig.modularity(membership)
        
        return modularity
    
    def get_community_statistics(self, community_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get statistics about community detection results.
        
        Args:
            community_results (Dict[str, Any]): Results from detect_communities
            
        Returns:
            Dict[str, Any]: Statistics dictionary
        """
        communities = community_results['communities']
        summaries = community_results['summary']
        
        if not communities:
            return {}
        
        community_sizes = [len(comm) for comm in communities]
        
        stats = {
            'total_communities': len(communities),
            'avg_community_size': np.mean(community_sizes),
            'max_community_size': max(community_sizes),
            'min_community_size': min(community_sizes),
            'modularity': community_results['modularity'],
            'algorithm': community_results['algorithm']
        }
        
        # Size distribution
        size_counts = {}
        for size in community_sizes:
            size_category = self._categorize_community_size(size)
            size_counts[size_category] = size_counts.get(size_category, 0) + 1
        
        stats['size_distribution'] = size_counts
        
        return stats
    
    def _categorize_community_size(self, size: int) -> str:
        """Categorize community by size."""
        if size == 1:
            return "singleton"
        elif size <= 5:
            return "small"
        elif size <= 15:
            return "medium"
        else:
            return "large"
    
    def filter_communities_by_size(self, communities: List[List[str]], 
                                min_size: int = 2, max_size: int = 50) -> List[List[str]]:
        """
        Filter communities by size criteria.
        
        Args:
            communities (List[List[str]]): List of communities
            min_size (int): Minimum community size
            max_size (int): Maximum community size
            
        Returns:
            List[List[str]]: Filtered communities
        """
        filtered = [
            comm for comm in communities
            if min_size <= len(comm) <= max_size
        ]
        
        logger.info(f"Filtered {len(communities)} communities down to {len(filtered)} "
                   f"(min_size={min_size}, max_size={max_size})")
        
        return filtered
