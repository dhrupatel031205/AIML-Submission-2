"""
Integration tests for AmbedkarGPT system.

Tests end-to-end pipeline functionality.
"""

import unittest
import tempfile
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.pipeline.ambedkargpt import AmbedkarGPT


class TestEndToEndPipeline(unittest.TestCase):
    """Test end-to-end pipeline functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.config_path = "config.yaml"
        self.sample_text = """
        Dr. B.R. Ambedkar was born on 14 April 1891 in Mhow, Madhya Pradesh. 
        He was a prominent Indian jurist, economist, social reformer, and politician.
        Ambedkar was the principal architect of the Constitution of India.
        He campaigned against social discrimination towards untouchables (Dalits).
        He converted to Buddhism in 1956 along with his followers.
        Ambedkar was awarded the Bharat Ratna posthumously in 1990.
        """
        
        # Create temporary PDF file (simplified test)
        self.temp_dir = tempfile.mkdtemp()
        self.test_pdf_path = os.path.join(self.temp_dir, "test_ambedkar.pdf")
        
        # For testing, we'll use a simple text file approach
        self.test_txt_path = os.path.join(self.temp_dir, "test_ambedkar.txt")
        with open(self.test_txt_path, 'w', encoding='utf-8') as f:
            f.write(self.sample_text)
    
    def tearDown(self):
        """Clean up test environment."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_system_initialization(self):
        """Test AmbedkarGPT system initialization."""
        ambedkargpt = AmbedkarGPT(self.config_path)
        
        # Check if components are initialized
        self.assertIsNotNone(ambedkargpt.chunker)
        self.assertIsNotNone(ambedkargpt.entity_extractor)
        self.assertIsNotNone(ambedkargpt.graph_builder)
        self.assertIsNotNone(ambedkargpt.community_detector)
        self.assertIsNotNone(ambedkargpt.local_search)
        self.assertIsNotNone(ambedkargpt.global_search)
        self.assertIsNotNone(ambedkargpt.llm_client)
        
        # Check system status
        status = ambedkargpt.get_system_status()
        self.assertTrue(status['initialized'])
        self.assertTrue(status['config_loaded'])
    
    def test_chunking_functionality(self):
        """Test semantic chunking functionality."""
        ambedkargpt = AmbedkarGPT(self.config_path)
        
        # Test chunking with sample text
        chunks = ambedkargpt.chunker.chunk_document(self.sample_text)
        
        self.assertGreater(len(chunks), 0, "Should generate at least one chunk")
        
        # Check chunk structure
        for chunk in chunks:
            self.assertIn('id', chunk)
            self.assertIn('text', chunk)
            self.assertIn('tokens', chunk)
            self.assertIn('embedding', chunk)
            self.assertGreater(len(chunk['text']), 0)
    
    def test_entity_extraction(self):
        """Test entity extraction functionality."""
        ambedkargpt = AmbedkarGPT(self.config_path)
        
        # Create test chunks
        test_chunks = [
            {
                'id': 1,
                'text': 'Dr. B.R. Ambedkar was born in Mhow, Madhya Pradesh.',
                'tokens': 50,
                'embedding': [0.1] * 384  # Dummy embedding
            }
        ]
        
        # Test entity extraction
        result = ambedkargpt.entity_extractor.extract_from_chunks(test_chunks)
        
        self.assertIn('entities', result)
        self.assertIn('relationships', result)
        self.assertGreater(len(result['entities']), 0)
    
    def test_graph_construction(self):
        """Test knowledge graph construction."""
        ambedkargpt = AmbedkarGPT(self.config_path)
        
        # Create test entities and relationships
        test_entities = [
            {'text': 'B.R. Ambedkar', 'label': 'PERSON', 'confidence': 0.9},
            {'text': 'Mhow', 'label': 'GPE', 'confidence': 0.8}
        ]
        
        test_relationships = [
            {'subject': 'B.R. Ambedkar', 'object': 'Mhow', 'predicate': 'born in', 'confidence': 0.8}
        ]
        
        test_chunks = [
            {'id': 1, 'text': 'Ambedkar was born in Mhow.', 'tokens': 20, 'embedding': [0.1] * 384}
        ]
        
        # Test graph construction
        graph = ambedkargpt.graph_builder.build_graph(test_entities, test_relationships, test_chunks)
        
        self.assertGreater(graph.number_of_nodes(), 0)
        self.assertGreater(graph.number_of_edges(), 0)
    
    def test_query_functionality(self):
        """Test query processing functionality."""
        ambedkargpt = AmbedkarGPT(self.config_path)
        
        # Setup minimal test data
        test_chunks = [
            {
                'id': 1,
                'text': 'Dr. B.R. Ambedkar was the architect of Indian Constitution.',
                'tokens': 30,
                'embedding': [0.1] * 384
            }
        ]
        ambedkargpt.chunks = test_chunks
        
        # Create minimal graph
        import networkx as nx
        test_graph = nx.Graph()
        test_graph.add_node("B.R. Ambedkar", type="PERSON", confidence=0.9)
        test_graph.add_node("Indian Constitution", type="DOCUMENT", confidence=0.8)
        test_graph.add_edge("B.R. Ambedkar", "Indian Constitution", 
                         predicate="architect", confidence=0.8, type="relationship")
        ambedkargpt.knowledge_graph = test_graph
        
        # Test query
        result = ambedkargpt.query("Who was the architect of Indian Constitution?", search_type="local")
        
        self.assertIn('question', result)
        self.assertIn('answer', result)
        self.assertIn('sources', result)
        self.assertEqual(result['question'], "Who was the architect of Indian Constitution?")
    
    def test_system_status(self):
        """Test system status reporting."""
        ambedkargpt = AmbedkarGPT(self.config_path)
        
        status = ambedkargpt.get_system_status()
        
        # Check required status fields
        required_fields = [
            'initialized', 'config_loaded', 'data_processed',
            'chunks_count', 'entities_count', 'relationships_count',
            'communities_count', 'graph_nodes', 'graph_edges', 'llm_status'
        ]
        
        for field in required_fields:
            self.assertIn(field, status)
    
    def test_configuration_loading(self):
        """Test configuration loading and default values."""
        ambedkargpt = AmbedkarGPT(self.config_path)
        
        # Check if configuration has required sections
        required_sections = ['chunking', 'graph', 'retrieval', 'models', 'llm']
        
        for section in required_sections:
            self.assertIn(section, ambedkargpt.config)
    
    def test_error_handling(self):
        """Test error handling in various scenarios."""
        ambedkargpt = AmbedkarGPT(self.config_path)
        
        # Test query without processed data
        result = ambedkargpt.query("Test question")
        self.assertIn('error', result)
        self.assertIsNone(result['answer'])
        
        # Test invalid search type (should default to hybrid)
        result = ambedkargpt.query("Test question", search_type="invalid")
        self.assertIn('answer', result)


def test_end_to_end_pipeline():
    """Run all integration tests."""
    # Create test suite
    suite = unittest.TestLoader().loadTestsFromTestCase(TestEndToEndPipeline)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Return success status
    return result.wasSuccessful()


if __name__ == '__main__':
    success = test_end_to_end_pipeline()
    sys.exit(0 if success else 1)
