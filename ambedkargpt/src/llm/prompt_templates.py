"""
Prompt templates for LLM integration.

Provides structured prompts for different tasks including
question answering, summarization, and graph analysis.
"""

from typing import Dict, Any, List


class PromptTemplates:
    """
    Collection of prompt templates for various LLM tasks.
    
    Provides structured prompts for question answering,
    summarization, and knowledge graph operations.
    """
    
    # System prompts
    SYSTEM_PROMPTS = {
        'ambedkar_expert': """You are an expert on Dr. B.R. Ambedkar's life, works, and philosophy. 
You have deep knowledge of his contributions to Indian society, his role in drafting the Constitution,
his views on caste system, untouchability, Buddhism, and social justice.
Always provide accurate, well-researched answers based on the provided context.
If the context doesn't contain sufficient information, acknowledge this limitation.""",
        
        'summarizer': """You are a text summarization expert. 
Create concise, informative summaries that capture the main ideas and key details.
Maintain factual accuracy and preserve important context.""",
        
        'entity_extractor': """You are an expert in named entity recognition and relationship extraction.
Identify important entities (people, places, organizations, concepts) and their relationships.
Focus on entities relevant to Dr. Ambedkar's life and work.""",
        
        'community_analyzer': """You are an expert in knowledge graph analysis.
Analyze communities of related entities and provide meaningful summaries
that capture the key themes and connections within each group."""
    }
    
    # Question answering templates
    QA_TEMPLATES = {
        'direct_answer': """Based on the following context about Dr. B.R. Ambedkar, please answer the question.

Context:
{context}

Question: {question}

Instructions:
1. Answer directly based on the provided context
2. If the context doesn't contain the answer, say so clearly
3. Be specific and cite relevant information
4. Keep the answer focused and informative

Answer:""",
        
        'detailed_analysis': """Please provide a detailed analysis of the following question about Dr. B.R. Ambedkar.

Context:
{context}

Question: {question}

Instructions:
1. Provide a comprehensive answer with multiple perspectives if relevant
2. Include specific examples and details from the context
3. Explain the significance of the topic
4. Connect to broader themes in Ambedkar's work
5. Acknowledge any limitations in the provided information

Answer:""",
        
        'comparison': """Compare and contrast the following aspects related to Dr. B.R. Ambedkar.

Context:
{context}

Question: {question}

Instructions:
1. Identify the key aspects being compared
2. Highlight similarities and differences
3. Provide context for why these comparisons matter
4. Use specific examples from the provided text

Answer:"""
    }
    
    # Summarization templates
    SUMMARIZATION_TEMPLATES = {
        'chunk_summary': """Summarize the following text chunk about Dr. B.R. Ambedkar.

Text:
{text}

Instructions:
1. Create a concise summary (2-3 sentences)
2. Capture the main point and key details
3. Focus on Ambedkar-related content
4. Maintain factual accuracy

Summary:""",
        
        'community_summary': """Create a summary for the following community of entities related to Dr. B.R. Ambedkar.

Community Entities:
{entities}

Related Texts:
{texts}

Instructions:
1. Identify the main theme connecting these entities
2. Summarize key information about this theme
3. Explain the significance in context of Ambedkar's work
4. Keep summary concise but comprehensive

Community Summary:""",
        
        'document_summary': """Provide a comprehensive summary of the following document about Dr. B.R. Ambedkar.

Document:
{text}

Instructions:
1. Capture the main topics and themes
2. Highlight Ambedkar's key contributions and views
3. Include important historical context
4. Organize information logically
5. Keep summary detailed but readable

Summary:"""
    }
    
    # Entity extraction templates
    ENTITY_TEMPLATES = {
        'extraction': """Extract entities and relationships from the following text about Dr. B.R. Ambedkar.

Text:
{text}

Instructions:
1. Identify all named entities (people, places, organizations, concepts)
2. Determine relationships between entities
3. Assign confidence scores to each extraction
4. Focus on entities relevant to Ambedkar's work

Output format:
Entities:
- Entity: [name], Type: [type], Confidence: [score]

Relationships:
- Subject: [entity1], Predicate: [relation], Object: [entity2], Confidence: [score]""",
        
        'disambiguation': """Disambiguate the following entity in the context of Dr. B.R. Ambedkar's work.

Entity: {entity}
Context: {context}

Instructions:
1. Determine the most likely meaning of the entity
2. Consider the historical and social context
3. Provide a brief explanation if needed
4. Focus on Ambedkar-related interpretations

Disambiguated Entity:"""
    }
    
    # Graph analysis templates
    GRAPH_TEMPLATES = {
        'community_analysis': """Analyze the following knowledge graph community for Dr. B.R. Ambedkar's work.

Community:
{community_data}

Instructions:
1. Identify the central theme or topic
2. Explain key relationships within the community
3. Assess the importance in Ambedkar's overall work
4. Note any interesting patterns or insights

Analysis:""",
        
        'path_analysis': """Analyze the following path in the knowledge graph about Dr. B.R. Ambedkar.

Path:
{path_data}

Instructions:
1. Explain the relationship between connected entities
2. Describe the significance of this connection
3. Provide context from Ambedkar's life and work
4. Note any implications or insights

Path Analysis:"""
    }
    
    @classmethod
    def get_system_prompt(cls, prompt_type: str) -> str:
        """Get system prompt by type."""
        return cls.SYSTEM_PROMPTS.get(prompt_type, cls.SYSTEM_PROMPTS['ambedkar_expert'])
    
    @classmethod
    def get_qa_prompt(cls, prompt_type: str, context: str, question: str) -> str:
        """Get question answering prompt by type."""
        template = cls.QA_TEMPLATES.get(prompt_type, cls.QA_TEMPLATES['direct_answer'])
        return template.format(context=context, question=question)
    
    @classmethod
    def get_summarization_prompt(cls, prompt_type: str, text: str, **kwargs) -> str:
        """Get summarization prompt by type."""
        template = cls.SUMMARIZATION_TEMPLATES.get(prompt_type, cls.SUMMARIZATION_TEMPLATES['chunk_summary'])
        
        # Handle additional parameters
        if prompt_type == 'community_summary':
            entities = kwargs.get('entities', '')
            texts = kwargs.get('texts', '')
            return template.format(entities=entities, texts=texts)
        else:
            return template.format(text=text)
    
    @classmethod
    def get_entity_prompt(cls, prompt_type: str, text: str, **kwargs) -> str:
        """Get entity extraction prompt by type."""
        template = cls.ENTITY_TEMPLATES.get(prompt_type, cls.ENTITY_TEMPLATES['extraction'])
        
        if prompt_type == 'disambiguation':
            entity = kwargs.get('entity', '')
            context = kwargs.get('context', '')
            return template.format(entity=entity, context=context)
        else:
            return template.format(text=text)
    
    @classmethod
    def get_graph_prompt(cls, prompt_type: str, data: str, **kwargs) -> str:
        """Get graph analysis prompt by type."""
        template = cls.GRAPH_TEMPLATES.get(prompt_type, cls.GRAPH_TEMPLATES['community_analysis'])
        return template.format(community_data=data)
    
    @classmethod
    def format_context_for_qa(cls, passages: List[str], max_length: int = 2000) -> str:
        """Format context passages for question answering."""
        if not passages:
            return "No relevant context available."
        
        context_parts = []
        current_length = 0
        
        for i, passage in enumerate(passages, 1):
            passage_text = f"[{i}] {passage.strip()}"
            if current_length + len(passage_text) > max_length:
                context_parts.append(f"[{i}] {passage.strip()[:max_length - current_length - 10]}...")
                break
            context_parts.append(passage_text)
            current_length += len(passage_text)
        
        return "\n\n".join(context_parts)
    
    @classmethod
    def create_rag_prompt(cls, question: str, retrieved_context: str, system_prompt: str = None) -> str:
        """Create a complete RAG prompt."""
        system_msg = system_prompt or cls.get_system_prompt('ambedkar_expert')
        
        full_prompt = f"""{system_msg}

{retrieved_context}

Question: {question}

Instructions:
1. Use the provided context to answer the question
2. If the context doesn't contain the answer, acknowledge this
3. Provide a clear, informative response
4. Cite specific information when possible
5. Focus on Dr. Ambedkar's perspective and contributions

Answer:"""
        
        return full_prompt
