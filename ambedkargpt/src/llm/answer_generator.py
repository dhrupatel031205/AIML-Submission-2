"""
Answer Generator for LLM responses.

Integrates retrieved information with LLM to generate
comprehensive answers about Dr. B.R. Ambedkar's works.
"""

from typing import Dict, Any, List, Optional
from loguru import logger

from .prompt_templates import PromptTemplates


class AnswerGenerator:
    """
    Generates answers using LLM with retrieved context.
    
    Integrates local and global search results with
    structured prompting for high-quality responses.
    """
    
    def __init__(self, llm_client):
        """
        Initialize AnswerGenerator.
        
        Args:
            llm_client: LLM client instance
        """
        self.llm_client = llm_client
        self.prompt_templates = PromptTemplates()
        
        logger.info("AnswerGenerator initialized")
    
    def generate_answer(self,
                    question: str,
                    local_results: Optional[List[Dict[str, Any]]] = None,
                    global_results: Optional[List[Dict[str, Any]]] = None,
                    search_type: str = "hybrid",
                    answer_style: str = "comprehensive") -> Dict[str, Any]:
        """
        Generate answer using retrieved information.
        
        Args:
            question (str): User's question
            local_results (Optional[List[Dict[str, Any]]): Local search results
            global_results (Optional[List[Dict[str, Any]]): Global search results
            search_type (str): Type of search performed
            answer_style (str): Style of answer ("direct", "comprehensive", "detailed")
            
        Returns:
            Dict[str, Any]: Generated answer with metadata
        """
        logger.info(f"Generating answer for: '{question[:50]}...' (style: {answer_style})")
        
        # Combine and format retrieved results
        combined_results = self._combine_results(local_results, global_results)
        formatted_context = self._format_retrieved_context(combined_results)
        
        # Select appropriate prompt template
        if answer_style == "direct":
            prompt = self.prompt_templates.get_qa_prompt("direct_answer", formatted_context, question)
        elif answer_style == "detailed":
            prompt = self.prompt_templates.get_qa_prompt("detailed_analysis", formatted_context, question)
        else:
            prompt = self.prompt_templates.get_qa_prompt("detailed_analysis", formatted_context, question)
        
        # Generate answer using LLM
        try:
            answer = self.llm_client.generate(prompt)
            
            # Prepare result metadata
            result = {
                'question': question,
                'answer': answer,
                'search_type': search_type,
                'answer_style': answer_style,
                'sources_used': len(combined_results),
                'local_results_count': len(local_results) if local_results else 0,
                'global_results_count': len(global_results) if global_results else 0,
                'context_length': len(formatted_context),
                'generation_metadata': {
                    'prompt_length': len(prompt),
                    'model': self.llm_client.model,
                    'temperature': self.llm_client.temperature
                }
            }
            
            logger.info(f"Generated {len(answer)} character answer using {len(combined_results)} sources")
            return result
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return {
                'question': question,
                'answer': f"Error generating answer: {str(e)}",
                'error': str(e),
                'search_type': search_type,
                'sources_used': 0
            }
    
    def _combine_results(self,
                      local_results: Optional[List[Dict[str, Any]]],
                      global_results: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Combine local and global search results.
        
        Args:
            local_results (Optional[List[Dict[str, Any]]): Local search results
            global_results (Optional[List[Dict[str, Any]]): Global search results
            
        Returns:
            List[Dict[str, Any]]: Combined results
        """
        combined = []
        
        # Add local results
        if local_results:
            for result in local_results:
                result['search_method'] = 'local'
                combined.append(result)
        
        # Add global results
        if global_results:
            for result in global_results:
                result['search_method'] = 'global'
                combined.append(result)
        
        # Remove duplicates based on content
        seen_content = set()
        unique_results = []
        
        for result in combined:
            content = result.get('content', '')
            if content not in seen_content:
                seen_content.add(content)
                unique_results.append(result)
        
        logger.info(f"Combined {len(local_results) if local_results else 0} local and {len(global_results) if global_results else 0} global results into {len(unique_results)} unique results")
        
        return unique_results
    
    def _format_retrieved_context(self, results: List[Dict[str, Any]]) -> str:
        """
        Format retrieved results for LLM context.
        
        Args:
            results (List[Dict[str, Any]]): Retrieved results
            
        Returns:
            str: Formatted context
        """
        if not results:
            return "No relevant information found in the document."
        
        # Sort results by score
        sorted_results = sorted(results, key=lambda x: x.get('score', x.get('final_ranking_score', 0.0)), reverse=True)
        
        # Format each result
        formatted_passages = []
        for i, result in enumerate(sorted_results[:10], 1):  # Limit to top 10
            content = result.get('content', '').strip()
            score = result.get('score', result.get('final_ranking_score', 0.0))
            search_method = result.get('search_method', 'unknown')
            entities = result.get('entities', [])
            
            passage = f"[{i}] {content}"
            
            # Add metadata
            metadata_parts = []
            metadata_parts.append(f"Score: {score:.3f}")
            metadata_parts.append(f"Method: {search_method}")
            if entities:
                metadata_parts.append(f"Entities: {', '.join(entities[:5])}")
            
            if metadata_parts:
                passage += f"\n   Metadata: {' | '.join(metadata_parts)}"
            
            formatted_passages.append(passage)
        
        return "\n\n".join(formatted_passages)
    
    def generate_comparison_answer(self,
                              question: str,
                              topic1: str,
                              topic2: str,
                              retrieved_context: str) -> Dict[str, Any]:
        """
        Generate comparison answer between two topics.
        
        Args:
            question (str): User's comparison question
            topic1 (str): First topic to compare
            topic2 (str): Second topic to compare
            retrieved_context (str): Retrieved context
            
        Returns:
            Dict[str, Any]: Comparison answer
        """
        logger.info(f"Generating comparison answer for: {topic1} vs {topic2}")
        
        prompt = self.prompt_templates.get_qa_prompt("comparison", retrieved_context, question)
        
        try:
            answer = self.llm_client.generate(prompt)
            
            result = {
                'question': question,
                'answer': answer,
                'type': 'comparison',
                'topics': [topic1, topic2],
                'context_length': len(retrieved_context)
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating comparison answer: {e}")
            return {
                'question': question,
                'answer': f"Error generating comparison: {str(e)}",
                'error': str(e),
                'type': 'comparison'
            }
    
    def generate_summary(self,
                     text: str,
                     summary_type: str = "chunk") -> Dict[str, Any]:
        """
        Generate summary of provided text.
        
        Args:
            text (str): Text to summarize
            summary_type (str): Type of summary ("chunk", "community", "document")
            
        Returns:
            Dict[str, Any]: Generated summary
        """
        logger.info(f"Generating {summary_type} summary for {len(text)} characters")
        
        prompt = self.prompt_templates.get_summarization_prompt(summary_type, text)
        
        try:
            summary = self.llm_client.generate(prompt)
            
            result = {
                'original_text': text,
                'summary': summary,
                'summary_type': summary_type,
                'original_length': len(text),
                'summary_length': len(summary),
                'compression_ratio': len(summary) / len(text) if len(text) > 0 else 0.0
            }
            
            logger.info(f"Generated {len(summary)} character summary (compression: {result['compression_ratio']:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            return {
                'original_text': text,
                'summary': f"Error generating summary: {str(e)}",
                'error': str(e),
                'summary_type': summary_type
            }
    
    def update_llm_parameters(self, **kwargs):
        """Update LLM generation parameters."""
        for param, value in kwargs.items():
            if hasattr(self.llm_client, param):
                setattr(self.llm_client, param, value)
                logger.info(f"Updated LLM parameter {param} to {value}")
    
    def get_generation_stats(self) -> Dict[str, Any]:
        """Get statistics about answer generation."""
        return {
            'llm_model': self.llm_client.model,
            'temperature': self.llm_client.temperature,
            'max_tokens': self.llm_client.max_tokens,
            'top_p': self.llm_client.top_p,
            'base_url': self.llm_client.base_url
        }
