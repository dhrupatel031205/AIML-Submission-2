"""
LLM Client for interacting with local language models.

Supports Ollama for local LLM inference with models like
Llama3, Mistral, and Gemma2.
"""

import json
import requests
from typing import Dict, Any, Optional, List
from loguru import logger


class LLMClient:
    """
    Client for interacting with local LLMs via Ollama.
    
    Supports various models and provides a unified interface for
    text generation with configurable parameters.
    """
    
    def __init__(self, 
                 model: str = "llama3:8b",
                 base_url: str = "http://localhost:11434",
                 temperature: float = 0.7,
                 max_tokens: int = 512,
                 top_p: float = 0.9):
        """
        Initialize LLMClient.
        
        Args:
            model (str): Model name (e.g., "llama3:8b", "mistral:7b")
            base_url (str): Ollama server URL
            temperature (float): Generation temperature
            max_tokens (int): Maximum tokens to generate
            top_p (float): Top-p sampling parameter
        """
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        
        logger.info(f"LLMClient initialized with model: {model}")
        logger.info(f"Ollama server: {base_url}")
        
        # Test connection
        self._test_connection()
    
    def _test_connection(self):
        """Test connection to Ollama server."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [model.get('name', '') for model in models]
                logger.info(f"Available models: {model_names}")
                
                if self.model not in model_names:
                    logger.warning(f"Model {self.model} not found in available models")
            else:
                logger.error("Failed to connect to Ollama server")
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
    
    def generate(self, 
                prompt: str,
                max_tokens: Optional[int] = None,
                temperature: Optional[float] = None,
                system_prompt: Optional[str] = None) -> str:
        """
        Generate text using the LLM.
        
        Args:
            prompt (str): Input prompt
            max_tokens (Optional[int]): Override max tokens
            temperature (Optional[float]): Override temperature
            system_prompt (Optional[str]): System prompt
            
        Returns:
            str: Generated text
        """
        # Prepare the request payload
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature if temperature is not None else self.temperature,
                "top_p": self.top_p,
                "num_predict": max_tokens if max_tokens is not None else self.max_tokens
            }
        }
        
        # Add system prompt if provided
        if system_prompt:
            payload["system"] = system_prompt
        
        try:
            logger.debug(f"Sending request to Ollama: {self.model}")
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                generated_text = result.get('response', '')
                
                logger.debug(f"Generated {len(generated_text)} characters")
                return generated_text
            else:
                logger.error(f"Ollama API error: {response.status_code} - {response.text}")
                return f"Error: Failed to generate response (HTTP {response.status_code})"
                
        except requests.exceptions.Timeout:
            logger.error("Request to Ollama timed out")
            return "Error: Request timed out"
        except requests.exceptions.ConnectionError:
            logger.error("Failed to connect to Ollama server")
            return "Error: Connection failed"
        except Exception as e:
            logger.error(f"Unexpected error during generation: {e}")
            return f"Error: {str(e)}"
    
    def generate_with_context(self,
                          query: str,
                          context: List[str],
                          max_tokens: Optional[int] = None,
                          temperature: Optional[float] = None) -> str:
        """
        Generate response with context from retrieved information.
        
        Args:
            query (str): User query
            context (List[str]): Retrieved context passages
            max_tokens (Optional[int]): Override max tokens
            temperature (Optional[float]): Override temperature
            
        Returns:
            str: Generated response with context
        """
        # Format context into prompt
        context_text = self._format_context(context)
        
        # Create prompt with context
        prompt = self._create_context_prompt(query, context_text)
        
        return self.generate(prompt, max_tokens, temperature)
    
    def _format_context(self, context: List[str]) -> str:
        """
        Format context passages for inclusion in prompt.
        
        Args:
            context (List[str]): List of context passages
            
        Returns:
            str: Formatted context
        """
        if not context:
            return "No relevant context found."
        
        formatted_context = []
        for i, passage in enumerate(context, 1):
            formatted_passage = f"[{i}] {passage.strip()}"
            formatted_context.append(formatted_passage)
        
        return "\n\n".join(formatted_context)
    
    def _create_context_prompt(self, query: str, context_text: str) -> str:
        """
        Create a prompt that includes context and query.
        
        Args:
            query (str): User query
            context_text (str): Formatted context passages
            
        Returns:
            str: Complete prompt
        """
        prompt = f"""You are an AI assistant specializing in Dr. B.R. Ambedkar's works and philosophy. 
Use the following context to answer the user's question accurately and comprehensively.

Context:
{context_text}

Question: {query}

Instructions:
1. Answer based primarily on the provided context
2. If context doesn't contain the answer, say so clearly
3. Be accurate and cite specific information when possible
4. Focus on Dr. Ambedkar's views, contributions, and philosophy
5. Provide a comprehensive but concise answer

Answer:"""
        
        return prompt
    
    def chat(self,
             messages: List[Dict[str, str]],
             max_tokens: Optional[int] = None,
             temperature: Optional[float] = None) -> str:
        """
        Generate response in chat format.
        
        Args:
            messages (List[Dict[str, str]]): Chat messages with 'role' and 'content'
            max_tokens (Optional[int]): Override max tokens
            temperature (Optional[float]): Override temperature
            
        Returns:
            str: Generated response
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature if temperature is not None else self.temperature,
                "top_p": self.top_p,
                "num_predict": max_tokens if max_tokens is not None else self.max_tokens
            }
        }
        
        try:
            logger.debug(f"Sending chat request to Ollama: {self.model}")
            
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                if 'message' in result:
                    generated_text = result['message'].get('content', '')
                else:
                    generated_text = result.get('response', '')
                
                logger.debug(f"Generated {len(generated_text)} characters")
                return generated_text
            else:
                logger.error(f"Ollama chat API error: {response.status_code} - {response.text}")
                return f"Error: Failed to generate response (HTTP {response.status_code})"
                
        except Exception as e:
            logger.error(f"Unexpected error during chat generation: {e}")
            return f"Error: {str(e)}"
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about available models.
        
        Returns:
            Dict[str, Any]: Model information
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                return response.json()
            else:
                return {"error": f"HTTP {response.status_code}"}
        except Exception as e:
            return {"error": str(e)}
    
    def list_models(self) -> List[str]:
        """
        List available models.
        
        Returns:
            List[str]: List of model names
        """
        model_info = self.get_model_info()
        if 'models' in model_info:
            return [model.get('name', '') for model in model_info['models']]
        return []
    
    def pull_model(self, model_name: str) -> bool:
        """
        Pull a model from Ollama.
        
        Args:
            model_name (str): Model name to pull
            
        Returns:
            bool: Success status
        """
        try:
            payload = {"name": model_name}
            response = requests.post(
                f"{self.base_url}/api/pull",
                json=payload,
                timeout=300  # Longer timeout for model download
            )
            
            if response.status_code == 200:
                logger.info(f"Successfully pulled model: {model_name}")
                return True
            else:
                logger.error(f"Failed to pull model {model_name}: {response.status_code}")
                return False
                
        except Exception as e:
            logger.error(f"Error pulling model {model_name}: {e}")
            return False
    
    def update_model(self, model: str):
        """
        Update the active model.
        
        Args:
            model (str): New model name
        """
        self.model = model
        logger.info(f"Updated model to: {model}")
    
    def update_parameters(self,
                       temperature: Optional[float] = None,
                       max_tokens: Optional[int] = None,
                       top_p: Optional[float] = None):
        """
        Update generation parameters.
        
        Args:
            temperature (Optional[float]): New temperature
            max_tokens (Optional[int]): New max tokens
            top_p (Optional[float]): New top_p value
        """
        if temperature is not None:
            self.temperature = temperature
        if max_tokens is not None:
            self.max_tokens = max_tokens
        if top_p is not None:
            self.top_p = top_p
        
        logger.info(f"Updated parameters: temp={self.temperature}, max_tokens={self.max_tokens}, top_p={self.top_p}")
    
    def health_check(self) -> Dict[str, Any]:
        """
        Check the health of the Ollama service.
        
        Returns:
            Dict[str, Any]: Health status
        """
        try:
            response = requests.get(f"{self.base_url}/api/version", timeout=5)
            if response.status_code == 200:
                return {
                    "status": "healthy",
                    "version": response.json().get("version", "unknown"),
                    "model": self.model
                }
            else:
                return {
                    "status": "unhealthy",
                    "error": f"HTTP {response.status_code}"
                }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }
