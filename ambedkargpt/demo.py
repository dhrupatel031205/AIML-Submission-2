#!/usr/bin/env python3
"""
Demo script for AmbedkarGPT system.

Demonstrates the complete SEMRAG pipeline with sample questions
about Dr. B.R. Ambedkar's works.
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.pipeline.ambedkargpt import AmbedkarGPT
from loguru import logger


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="AmbedkarGPT Demo - SEMRAG System for Dr. B.R. Ambedkar's Works")
    parser.add_argument(
        "--pdf", 
        type=str, 
        default="data/Ambedkar_book.pdf",
        help="Path to Ambedkar book PDF file"
    )
    parser.add_argument(
        "--reprocess", 
        action="store_true",
        help="Force reprocessing of PDF document"
    )
    parser.add_argument(
        "--interactive", 
        action="store_true",
        help="Run in interactive mode"
    )
    parser.add_argument(
        "--questions", 
        nargs="*",
        help="List of questions to answer"
    )
    parser.add_argument(
        "--search-type", 
        choices=["local", "global", "hybrid"],
        default="hybrid",
        help="Type of search to perform"
    )
    
    args = parser.parse_args()
    
    # Initialize AmbedkarGPT
    print("🚀 Initializing AmbedkarGPT...")
    ambedkargpt = AmbedkarGPT()
    
    # Process document
    pdf_path = args.pdf
    if not os.path.exists(pdf_path):
        logger.error(f"PDF file not found: {pdf_path}")
        print(f"❌ Error: PDF file not found: {pdf_path}")
        return
    
    print(f"📚 Processing document: {pdf_path}")
    success = ambedkargpt.process_document(pdf_path, force_reprocess=args.reprocess)
    
    if not success:
        logger.error("Failed to process document")
        print("❌ Error: Failed to process document")
        return
    
    print("✅ Document processed successfully!")
    
    # Display system status
    status = ambedkargpt.get_system_status()
    print(f"\n📊 System Status:")
    print(f"   Chunks: {status['chunks_count']}")
    print(f"   Entities: {status['entities_count']}")
    print(f"   Relationships: {status['relationships_count']}")
    print(f"   Communities: {status['communities_count']}")
    print(f"   Graph Nodes: {status['graph_nodes']}")
    print(f"   Graph Edges: {status['graph_edges']}")
    
    # Sample questions if none provided
    if not args.questions:
        args.questions = [
            "What were Dr. Ambedkar's views on the caste system?",
            "What is the Annihilation of Caste?",
            "How did Dr. Ambedkar contribute to the Indian Constitution?",
            "What were Dr. Ambedkar's educational achievements?",
            "What is Dr. Ambedkar's critique of untouchability?"
        ]
    
    # Interactive mode
    if args.interactive:
        print("\n🤖 Interactive Mode - Type 'quit' to exit")
        print("=" * 50)
        
        while True:
            try:
                question = input("\n❓ Ask a question about Dr. Ambedkar: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if not question:
                    continue
                
                # Process question
                print(f"\n🔍 Searching: {question}")
                result = ambedkargpt.query(
                    question, 
                    search_type=args.search_type
                )
                
                # Display answer
                display_result(result)
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                logger.error(f"Error in interactive mode: {e}")
                print(f"❌ Error: {e}")
    
    # Batch mode
    else:
        print(f"\n🎯 Processing {len(args.questions)} questions...")
        print("=" * 50)
        
        for i, question in enumerate(args.questions, 1):
            print(f"\n❓ Question {i}: {question}")
            print("-" * 30)
            
            # Process question
            result = ambedkargpt.query(
                question, 
                search_type=args.search_type
            )
            
            # Display answer
            display_result(result)
            
            print("\n" + "=" * 50)
        
        print(f"\n✅ Completed {len(args.questions)} questions")


def display_result(result):
    """Display query result in a formatted way."""
    if 'error' in result:
        print(f"❌ Error: {result['error']}")
        return
    
    question = result['question']
    answer = result['answer']
    sources = result['sources']
    stats = result['statistics']
    
    print(f"🤖 Answer ({result['retrieval_type']} search):")
    print(f"   {answer}")
    
    if sources:
        print(f"\n📚 Sources ({len(sources)} used):")
        for i, source in enumerate(sources[:3], 1):  # Show top 3 sources
            score = source.get('score', 0.0)
            entities = source.get('entities', [])
            content = source.get('content', '')[:100] + "..." if len(source.get('content', '')) > 100 else source.get('content', '')
            
            print(f"   {i}. Score: {score:.3f}")
            if entities:
                print(f"      Entities: {', '.join(entities[:5])}")
            print(f"      Content: {content}")
    
    print(f"\n📊 Statistics:")
    print(f"   Chunks used: {stats['chunks_used']}")
    print(f"   Average score: {stats['avg_score']:.3f}")
    print(f"   Search type: {stats['search_type']}")


if __name__ == "__main__":
    main()
