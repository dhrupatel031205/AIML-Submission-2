"""
AmbedkarGPT Main Pipeline.

Integrates all SEMRAG components into a unified system for
answering questions about Dr. B.R. Ambedkar's works.
"""

import os
import pickle
import yaml
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from loguru import logger

from ..chunking import SemanticChunker
from ..graph import EntityExtractor, GraphBuilder, CommunityDetector, GraphSummarizer
from ..retrieval import LocalGraphSearch, GlobalGraphSearch, ContentRanker
from ..llm import LLMClient


class AmbedkarGPT:
    """
    Main pipeline for AmbedkarGPT RAG system.
    
    Integrates semantic chunking, knowledge graph construction,
    community detection, retrieval, and LLM generation.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize AmbedkarGPT pipeline.
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self._setup_logging()
        
        # Initialize components
        self.chunker = SemanticChunker(
            similarity_threshold=self.config['chunking']['similarity_threshold'],
            buffer_size=self.config['chunking']['buffer_size'],
            max_tokens=self.config['chunking']['max_tokens'],
            sub_chunk_tokens=self.config['chunking']['sub_chunk_tokens'],
            embedding_model=self.config['models']['embedding_model']
        )
        
        self.entity_extractor = EntityExtractor(
            spacy_model=self.config['models']['spacy_model'],
            min_entity_frequency=self.config['graph']['min_entity_frequency']
        )
        
        self.graph_builder = GraphBuilder(
            entity_similarity_threshold=self.config['graph']['entity_similarity_threshold']
        )
        
        self.community_detector = CommunityDetector(
            algorithm=self.config['graph']['community_algorithm'],
            resolution=self.config['graph']['community_resolution']
        )
        
        self.graph_summarizer = GraphSummarizer()
        
        self.local_search = LocalGraphSearch(
            embedding_model=self.config['models']['embedding_model'],
            entity_threshold=self.config['retrieval']['local']['entity_threshold'],
            document_threshold=self.config['retrieval']['local']['document_threshold'],
            top_k=self.config['retrieval']['local']['top_k']
        )
        
        self.global_search = GlobalGraphSearch(
            embedding_model=self.config['models']['embedding_model'],
            top_k_communities=self.config['retrieval']['global']['top_k_communities'],
            top_k_points=self.config['retrieval']['global']['top_k_points']
        )
        
        self.content_ranker = ContentRanker(
            embedding_model=self.config['models']['embedding_model']
        )
        
        self.llm_client = LLMClient(
            model=self.config['models']['llm_model'],
            base_url=self.config['llm']['base_url'],
            temperature=self.config['llm']['temperature'],
            max_tokens=self.config['llm']['max_tokens'],
            top_p=self.config['llm']['top_p']
        )
        
        # Storage for processed data
        self.chunks = []
        self.knowledge_graph = None
        self.entities = []
        self.relationships = []
        self.community_summaries = []
        
        logger.info("AmbedkarGPT pipeline initialized successfully")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found, using defaults")
            return self._get_default_config()
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'chunking': {
                'similarity_threshold': 0.3,
                'buffer_size': 2,
                'max_tokens': 1024,
                'sub_chunk_tokens': 128
            },
            'graph': {
                'min_entity_frequency': 2,
                'entity_similarity_threshold': 0.7,
                'community_algorithm': 'leiden',
                'community_resolution': 1.0
            },
            'retrieval': {
                'local': {
                    'entity_threshold': 0.5,
                    'document_threshold': 0.4,
                    'top_k': 5
                },
                'global': {
                    'top_k_communities': 3,
                    'top_k_points': 5
                }
            },
            'models': {
                'embedding_model': 'all-MiniLM-L6-v2',
                'spacy_model': 'en_core_web_sm',
                'llm_model': 'llama3:8b'
            },
            'llm': {
                'base_url': 'http://localhost:11434',
                'temperature': 0.7,
                'max_tokens': 512,
                'top_p': 0.9
            }
        }
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_level = self.config.get('logging', {}).get('level', 'INFO')
        logger.remove()  # Remove default handler
        logger.add(
            "ambedkargpt.log",
            rotation="10 MB",
            retention="7 days",
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}"
        )
        logger.add(
            lambda msg: print(msg, end=''),
            level=log_level,
            format="{time:HH:mm:ss} | {level} | {message}"
        )
    
    def process_document(self, pdf_path: str, force_reprocess: bool = False) -> bool:
        """
        Process PDF document through the complete pipeline.
        
        Args:
            pdf_path (str): Path to PDF file
            force_reprocess (bool): Whether to force reprocessing
            
        Returns:
            bool: Success status
        """
        logger.info(f"Processing document: {pdf_path}")
        
        # Check if already processed
        processed_data_path = self.config.get('paths', {}).get('processed_data', 'data/processed/')
        chunks_path = os.path.join(processed_data_path, 'chunks.json')
        graph_path = os.path.join(processed_data_path, 'knowledge_graph.pkl')
        
        if not force_reprocess and os.path.exists(chunks_path) and os.path.exists(graph_path):
            logger.info("Loading previously processed data")
            try:
                self._load_processed_data(chunks_path, graph_path)
                return True
            except Exception as e:
                logger.warning(f"Failed to load processed data: {e}")
        
        # Step 1: Extract text from PDF
        try:
            import PyPDF2
            
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            
            logger.info(f"Extracted {len(text)} characters from PDF")
            
        except ImportError:
            logger.error("PyPDF2 not installed. Please install with: pip install PyPDF2")
            return False
        except Exception as e:
            logger.error(f"Error extracting PDF: {e}")
            return False
        
        # Step 2: Semantic chunking
        logger.info("Starting semantic chunking")
        self.chunks = self.chunker.chunk_document(text)
        
        if not self.chunks:
            logger.error("No chunks generated from document")
            return False
        
        logger.info(f"Generated {len(self.chunks)} chunks")
        
        # Step 3: Entity and relationship extraction
        logger.info("Extracting entities and relationships")
        extraction_result = self.entity_extractor.extract_from_chunks(self.chunks)
        self.entities = extraction_result['entities']
        self.relationships = extraction_result['relationships']
        
        logger.info(f"Extracted {len(self.entities)} entities and {len(self.relationships)} relationships")
        
        # Step 4: Knowledge graph construction
        logger.info("Building knowledge graph")
        self.knowledge_graph = self.graph_builder.build_graph(
            self.entities, self.relationships, self.chunks
        )
        
        # Add chunk embeddings to graph
        self.graph_builder.add_chunk_embeddings(self.knowledge_graph, self.chunks)
        
        logger.info(f"Built graph with {self.knowledge_graph.number_of_nodes()} nodes and {self.knowledge_graph.number_of_edges()} edges")
        
        # Step 5: Community detection
        logger.info("Detecting communities")
        community_result = self.community_detector.detect_communities(self.knowledge_graph)
        communities = community_result['communities']
        
        logger.info(f"Detected {len(communities)} communities")
        
        # Step 6: Community summarization
        logger.info("Generating community summaries")
        self.community_summaries = self.graph_summarizer.generate_community_summaries(
            self.knowledge_graph, communities, self.chunks
        )
        
        logger.info(f"Generated {len(self.community_summaries)} community summaries")
        
        # Step 7: Save processed data
        self._save_processed_data(chunks_path, graph_path)
        
        logger.info("Document processing completed successfully")
        return True
    
    def _load_processed_data(self, chunks_path: str, graph_path: str):
        """Load previously processed data."""
        # Load chunks
        self.chunks = self.chunker.load_chunks(chunks_path)
        
        # Load knowledge graph
        self.knowledge_graph = self.graph_builder.load_graph(graph_path)
        
        # Extract entities and relationships from graph
        self.entities = []
        self.relationships = []
        
        for node in self.knowledge_graph.nodes():
            node_data = self.knowledge_graph.nodes[node]
            self.entities.append({
                'text': node,
                'label': node_data.get('type', 'UNKNOWN'),
                'confidence': node_data.get('confidence', 0.0),
                'chunk_ids': node_data.get('chunk_ids', [])
            })
        
        for u, v, data in self.knowledge_graph.edges(data=True):
            if data.get('type') == 'relationship':
                self.relationships.append({
                    'subject': u,
                    'object': v,
                    'predicate': data.get('predicate', 'related to'),
                    'confidence': data.get('confidence', 0.0),
                    'chunk_id': data.get('chunk_id', '')
                })
        
        logger.info(f"Loaded {len(self.chunks)} chunks, {len(self.entities)} entities, {len(self.relationships)} relationships")
    
    def _save_processed_data(self, chunks_path: str, graph_path: str):
        """Save processed data to files."""
        os.makedirs(os.path.dirname(chunks_path), exist_ok=True)
        os.makedirs(os.path.dirname(graph_path), exist_ok=True)
        
        # Save chunks
        self.chunker.save_chunks(self.chunks, chunks_path)
        
        # Save knowledge graph
        self.graph_builder.save_graph(self.knowledge_graph, graph_path)
        
        logger.info(f"Saved processed data to {chunks_path} and {graph_path}")
    
    def query(self, 
              question: str,
              search_type: str = "hybrid",
              history: Optional[str] = None,
              top_k: Optional[int] = None) -> Dict[str, Any]:
        """
        Answer a question using the SEMRAG system.
        
        Args:
            question (str): User's question
            search_type (str): "local", "global", or "hybrid"
            history (Optional[str]): Conversation history
            top_k (Optional[int]): Override top_k results
            
        Returns:
            Dict[str, Any]: Query results with answer
        """
        logger.info(f"Processing query: '{question[:50]}...' (type: {search_type})")
        
        if not self.knowledge_graph or not self.chunks:
            return {
                'error': 'No processed data available. Please process a document first.',
                'answer': None,
                'sources': []
            }
        
        # Perform retrieval based on search type
        if search_type == "local":
            local_results = self.local_search.search(
                question, self.knowledge_graph, self.chunks, history
            )
            retrieved_results = local_results['ranked_results']
            
        elif search_type == "global":
            if not self.community_summaries:
                return {
                    'error': 'No community summaries available. Please process a document first.',
                    'answer': None,
                    'sources': []
                }
            
            global_results = self.global_search.search(
                question, self.knowledge_graph, self.community_summaries, self.chunks
            )
            retrieved_results = global_results['ranked_results']
            
        elif search_type == "hybrid":
            # Combine local and global results
            local_results = self.local_search.search(
                question, self.knowledge_graph, self.chunks, history
            )
            
            if self.community_summaries:
                global_results = self.global_search.search(
                    question, self.knowledge_graph, self.community_summaries, self.chunks
                )
                
                # Combine and rerank
                combined_results = local_results['ranked_results'] + global_results['ranked_results']
                retrieved_results = self.content_ranker.rank_results(
                    question, combined_results, strategy="combined", top_k=top_k or 10
                )
            else:
                retrieved_results = local_results['ranked_results']
        
        # Step 2: Generate answer using LLM
        logger.info("Generating answer using LLM")
        
        # Prepare context for LLM
        context_passages = [result['content'] for result in retrieved_results]
        
        # Generate answer
        answer = self.llm_client.generate_with_context(
            question, context_passages
        )
        
        # Prepare sources
        sources = []
        for result in retrieved_results:
            sources.append({
                'content': result['content'],
                'chunk_id': result.get('chunk_id'),
                'score': result.get('final_ranking_score', 0.0),
                'entities': result.get('entities', []),
                'metadata': result.get('metadata', {})
            })
        
        # Return results
        return {
            'question': question,
            'answer': answer,
            'sources': sources,
            'retrieval_type': search_type,
            'retrieved_count': len(retrieved_results),
            'processing_time': None,  # TODO: Add timing
            'statistics': {
                'chunks_used': len(retrieved_results),
                'search_type': search_type,
                'avg_score': np.mean([r.get('final_ranking_score', 0.0) for r in retrieved_results]) if retrieved_results else 0.0
            }
        }
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get current system status and statistics.
        
        Returns:
            Dict[str, Any]: System status
        """
        status = {
            'initialized': True,
            'config_loaded': bool(self.config),
            'data_processed': bool(self.chunks and self.knowledge_graph),
            'chunks_count': len(self.chunks),
            'entities_count': len(self.entities),
            'relationships_count': len(self.relationships),
            'communities_count': len(self.community_summaries),
            'graph_nodes': self.knowledge_graph.number_of_nodes() if self.knowledge_graph else 0,
            'graph_edges': self.knowledge_graph.number_of_edges() if self.knowledge_graph else 0,
            'llm_status': self.llm_client.health_check()
        }
        
        return status
    
    def update_config(self, new_config: Dict[str, Any]):
        """
        Update system configuration.
        
        Args:
            new_config (Dict[str, Any]): New configuration values
        """
        self.config.update(new_config)
        logger.info("Configuration updated")
        
        # Reinitialize components with new config
        # TODO: Reinitialize components as needed
    
    def reset_data(self):
        """Reset all processed data."""
        self.chunks = []
        self.knowledge_graph = None
        self.entities = []
        self.relationships = []
        self.community_summaries = []
        
        logger.info("All data reset")
    
    def export_data(self, export_path: str) -> bool:
        """
        Export processed data for backup or sharing.
        
        Args:
            export_path (str): Path to export data
            
        Returns:
            bool: Success status
        """
        try:
            os.makedirs(export_path, exist_ok=True)
            
            # Export chunks
            chunks_path = os.path.join(export_path, 'chunks.json')
            self.chunker.save_chunks(self.chunks, chunks_path)
            
            # Export graph
            graph_path = os.path.join(export_path, 'knowledge_graph.pkl')
            self.graph_builder.save_graph(self.knowledge_graph, graph_path)
            
            # Export entities and relationships
            entities_path = os.path.join(export_path, 'entities.json')
            relationships_path = os.path.join(export_path, 'relationships.json')
            communities_path = os.path.join(export_path, 'communities.json')
            
            import json
            with open(entities_path, 'w', encoding='utf-8') as f:
                json.dump(self.entities, f, indent=2, ensure_ascii=False)
            
            with open(relationships_path, 'w', encoding='utf-8') as f:
                json.dump(self.relationships, f, indent=2, ensure_ascii=False)
            
            with open(communities_path, 'w', encoding='utf-8') as f:
                json.dump(self.community_summaries, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Data exported to {export_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export data: {e}")
            return False
