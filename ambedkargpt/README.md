# AmbedkarGPT - SEMRAG-Based Q&A System

A fully functional RAG system following the SEMRAG research paper's approach for answering questions about Dr. B.R. Ambedkar's works.

## Overview

This system implements the SEMRAG framework with:
- **Semantic Chunking**: Groups sentences based on cosine similarity using sentence embeddings
- **Knowledge Graph Construction**: Extracts entities and relationships to build structured knowledge
- **Dual Retrieval Strategies**: Local and Global RAG search methods
- **LLM Integration**: Uses local LLM for response generation

## Architecture

```
Ambedkar_book.pdf → Semantic Chunking → Knowledge Graph → Local/Global Search → LLM Response
```

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download required models:
```bash
python -m spacy download en_core_web_sm
```

4. Set up Ollama (for local LLM):
```bash
# Install Ollama first, then:
ollama pull llama3:8b
# or
ollama pull mistral:7b
```

## Usage

### Quick Demo
```bash
python demo.py
```

### Full Pipeline
```python
from src.pipeline.ambedkargpt import AmbedkarGPT

# Initialize system
rag_system = AmbedkarGPT()

# Process document
rag_system.process_document("data/Ambedkar_book.pdf")

# Ask questions
response = rag_system.query("What were Dr. Ambedkar's views on caste system?")
print(response)
```

## Project Structure

```
ambedkargpt/
├── data/
│   ├── Ambedkar_book.pdf
│   └── processed/
│       ├── chunks.json
│       └── knowledge_graph.pkl
├── src/
│   ├── chunking/
│   │   ├── semantic_chunker.py
│   │   └── buffer_merger.py
│   ├── graph/
│   │   ├── entity_extractor.py
│   │   ├── graph_builder.py
│   │   ├── community_detector.py
│   │   └── summarizer.py
│   ├── retrieval/
│   │   ├── local_search.py
│   │   ├── global_search.py
│   │   └── ranker.py
│   ├── llm/
│   │   ├── llm_client.py
│   │   ├── prompt_templates.py
│   │   └── answer_generator.py
│   └── pipeline/
│       └── ambedkargpt.py
├── tests/
├── config.yaml
├── requirements.txt
├── setup.py
└── demo.py
```

## Key Features

- **Algorithm 1 Implementation**: Semantic chunking via cosine similarity
- **Equation 4 & 5**: Local and Global Graph RAG Search
- **Community Detection**: Leiden algorithm for entity grouping
- **Local LLM Support**: Works with Ollama (Llama3, Mistral)
- **Configurable Parameters**: Buffer size, thresholds, token limits

## Configuration

Edit `config.yaml` to adjust:
- Buffer size for semantic chunking
- Similarity thresholds
- LLM model selection
- Token limits

## Evaluation

The system includes sample questions for demonstration:
1. "What were Dr. Ambedkar's views on the caste system?"
2. "How did Dr. Ambedkar contribute to the Indian Constitution?"
3. "What was Dr. Ambedkar's educational background?"

## Requirements

- Python 3.9+
- Ollama (for local LLM)
- 8GB+ RAM recommended
- GPU optional but recommended for embeddings

## References

Based on the SEMRAG research paper: "SEMRAG: SEMANTIC KNOWLEDGE-AUGMENTED RAG FOR IMPROVED QUESTION-ANSWERING"
