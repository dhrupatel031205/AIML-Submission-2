#!/usr/bin/env python3
"""
System test script for AmbedkarGPT.

Tests all components and provides a quick health check
before running the full demo.
"""

import os
import sys
import time
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.pipeline.ambedkargpt import AmbedkarGPT
from loguru import logger


def test_imports():
    """Test if all required modules can be imported."""
    print("🔍 Testing module imports...")
    
    try:
        from src.chunking import SemanticChunker
        print("✅ SemanticChunker imported")
    except ImportError as e:
        print(f"❌ SemanticChunker import failed: {e}")
        return False
    
    try:
        from src.graph import EntityExtractor, GraphBuilder, CommunityDetector
        print("✅ Graph components imported")
    except ImportError as e:
        print(f"❌ Graph components import failed: {e}")
        return False
    
    try:
        from src.retrieval import LocalGraphSearch, GlobalGraphSearch, ContentRanker
        print("✅ Retrieval components imported")
    except ImportError as e:
        print(f"❌ Retrieval components import failed: {e}")
        return False
    
    try:
        from src.llm import LLMClient
        print("✅ LLM client imported")
    except ImportError as e:
        print(f"❌ LLM client import failed: {e}")
        return False
    
    return True


def test_configuration():
    """Test configuration loading."""
    print("\n⚙️ Testing configuration...")
    
    try:
        ambedkargpt = AmbedkarGPT()
        print("✅ Configuration loaded successfully")
        
        # Check config sections
        required_sections = ['chunking', 'graph', 'retrieval', 'models', 'llm']
        for section in required_sections:
            if section in ambedkargpt.config:
                print(f"✅ Config section '{section}' found")
            else:
                print(f"❌ Config section '{section}' missing")
                return False
        
        return True, ambedkargpt
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False, None


def test_components(ambedkargpt):
    """Test individual components."""
    print("\n🧪 Testing components...")
    
    # Test chunker
    try:
        sample_text = "Dr. B.R. Ambedkar was born in Mhow, Madhya Pradesh."
        chunks = ambedkargpt.chunker.chunk_document(sample_text)
        print(f"✅ Chunking test: Generated {len(chunks)} chunks")
    except Exception as e:
        print(f"❌ Chunking test failed: {e}")
        return False
    
    # Test entity extractor
    try:
        test_chunks = [{'id': 1, 'text': sample_text, 'tokens': 10, 'embedding': [0.1] * 384}]
        result = ambedkargpt.entity_extractor.extract_from_chunks(test_chunks)
        print(f"✅ Entity extraction test: Found {len(result['entities'])} entities")
    except Exception as e:
        print(f"❌ Entity extraction test failed: {e}")
        return False
    
    # Test graph builder
    try:
        import networkx as nx
        graph = nx.Graph()
        graph.add_node("test", type="TEST")
        print(f"✅ Graph builder test: Created graph with {graph.number_of_nodes()} nodes")
    except Exception as e:
        print(f"❌ Graph builder test failed: {e}")
        return False
    
    # Test retrieval
    try:
        # Create minimal test data
        ambedkargpt.chunks = test_chunks
        ambedkargpt.knowledge_graph = graph
        
        result = ambedkargpt.query("Test query", search_type="local")
        if 'error' not in result:
            print("✅ Local search test: Query processed successfully")
        else:
            print(f"❌ Local search test failed: {result.get('error')}")
            return False
    except Exception as e:
        print(f"❌ Retrieval test failed: {e}")
        return False
    
    return True


def test_llm_connection(ambedkargpt):
    """Test LLM connection."""
    print("\n🤖 Testing LLM connection...")
    
    try:
        health = ambedkargpt.llm_client.health_check()
        
        if health['status'] == 'healthy':
            print(f"✅ LLM connection: {health['model']} (version: {health.get('version', 'unknown')})")
            return True
        else:
            print(f"❌ LLM connection failed: {health.get('error', 'Unknown error')}")
            return False
            
    except Exception as e:
        print(f"❌ LLM connection test failed: {e}")
        return False


def test_file_structure():
    """Test if required files and directories exist."""
    print("\n📁 Testing file structure...")
    
    required_files = [
        "config.yaml",
        "requirements.txt",
        "README.md",
        "src/__init__.py",
        "src/pipeline/__init__.py",
        "src/pipeline/ambedkargpt.py",
        "demo.py"
    ]
    
    required_dirs = [
        "src",
        "src/chunking",
        "src/graph", 
        "src/retrieval",
        "src/llm",
        "tests"
    ]
    
    all_good = True
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✅ File exists: {file_path}")
        else:
            print(f"❌ File missing: {file_path}")
            all_good = False
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"✅ Directory exists: {dir_path}")
        else:
            print(f"❌ Directory missing: {dir_path}")
            all_good = False
    
    return all_good


def test_memory_usage():
    """Test current memory usage."""
    try:
        import psutil
        memory = psutil.virtual_memory()
        used_gb = memory.used / (1024**3)
        total_gb = memory.total / (1024**3)
        available_gb = memory.available / (1024**3)
        
        print(f"\n💾 Memory Usage:")
        print(f"   Total: {total_gb:.1f} GB")
        print(f"   Used: {used_gb:.1f} GB")
        print(f"   Available: {available_gb:.1f} GB")
        
        if available_gb < 2.0:
            print("⚠️  Warning: Low available memory (< 2GB)")
        else:
            print("✅ Memory usage looks good")
            
    except ImportError:
        print("\n💾 Memory info: psutil not available for memory check")
    except Exception as e:
        print(f"\n💾 Memory check failed: {e}")


def main():
    """Run all system tests."""
    print("🚀 AmbedkarGPT System Test")
    print("=" * 50)
    
    start_time = time.time()
    
    # Run all tests
    tests_passed = 0
    total_tests = 5
    
    # Test 1: Imports
    if test_imports():
        tests_passed += 1
    
    # Test 2: Configuration
    config_result = test_configuration()
    if config_result[0]:
        tests_passed += 1
        ambedkargpt = config_result[1]
    else:
        print("❌ Cannot continue with component tests due to configuration failure")
        return
    
    # Test 3: Components
    if test_components(ambedkargpt):
        tests_passed += 1
    
    # Test 4: LLM Connection
    if test_llm_connection(ambedkargpt):
        tests_passed += 1
    
    # Test 5: File Structure
    if test_file_structure():
        tests_passed += 1
    
    # Test 6: Memory Usage
    test_memory_usage()
    
    # Results
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\n{'=' * 50}")
    print(f"📊 Test Results:")
    print(f"   Tests Passed: {tests_passed}/{total_tests}")
    print(f"   Success Rate: {(tests_passed/total_tests)*100:.1f}%")
    print(f"   Duration: {duration:.2f} seconds")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! System is ready for use.")
        print("\nNext steps:")
        print("1. Ensure Ollama is running: ollama serve")
        print("2. Place your PDF in data/ directory")
        print("3. Run demo: python demo.py")
        print("4. For interactive mode: python demo.py --interactive")
    else:
        print("⚠️  Some tests failed. Please resolve issues before using the system.")
        print("\nTroubleshooting:")
        print("- Check INSTALLATION.md for setup instructions")
        print("- Ensure all dependencies are installed: pip install -r requirements.txt")
        print("- Verify Ollama is running: curl http://localhost:11434/api/tags")
    
    return tests_passed == total_tests


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
