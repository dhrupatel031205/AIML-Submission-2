"""
Entity Extractor for knowledge graph construction.

Extracts entities and relationships from text chunks using spaCy NLP
and dependency parsing for relationship identification.
"""

import re
import numpy as np
from typing import List, Dict, Any, Tuple, Set
from collections import Counter, defaultdict
import spacy
from loguru import logger


class EntityExtractor:
    """
    Extracts entities and relationships from text chunks for knowledge graph construction.
    
    Uses spaCy for Named Entity Recognition (NER) and dependency parsing
    to identify entities and their relationships within text chunks.
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm", min_entity_frequency: int = 2):
        """
        Initialize the EntityExtractor.
        
        Args:
            spacy_model (str): Name of spaCy model to use
            min_entity_frequency (int): Minimum frequency for entity to be included
        """
        self.spacy_model = spacy_model
        self.min_entity_frequency = min_entity_frequency
        
        logger.info(f"Loading spaCy model: {spacy_model}")
        try:
            self.nlp = spacy.load(spacy_model)
            logger.info("spaCy model loaded successfully")
        except OSError:
            logger.error(f"spaCy model {spacy_model} not found. Please install it with:")
            logger.error(f"python -m spacy download {spacy_model}")
            raise
        
        # Entity types to focus on for Ambedkar's works
        self.relevant_entity_types = {
            'PERSON', 'ORG', 'GPE', 'NORP', 'EVENT', 'WORK_OF_ART', 
            'LAW', 'DATE', 'TIME', 'PERCENT', 'MONEY', 'QUANTITY'
        }
        
        # Relationship patterns
        self.relationship_patterns = [
            # Subject-Verb-Object patterns
            {'pattern': [{'DEP': 'nsubj'}, {'DEP': 'ROOT'}, {'DEP': 'dobj'}]},
            
            # Apposition patterns (X, Y, ...)
            {'pattern': [{'DEP': 'appos'}]},
            
            # Compound patterns
            {'pattern': [{'DEP': 'compound'}]},
            
            # Prepositional object patterns
            {'pattern': [{'DEP': 'prep'}, {'DEP': 'pobj'}]},
        ]
    
    def extract_entities_from_chunk(self, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract entities from a single text chunk.
        
        Args:
            chunk (Dict[str, Any]): Text chunk with 'text' field
            
        Returns:
            List[Dict[str, Any]]: List of extracted entities with metadata
        """
        text = chunk['text']
        chunk_id = chunk.get('id', 'unknown')
        
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            if ent.label_ in self.relevant_entity_types:
                entity_info = {
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char,
                    'chunk_id': chunk_id,
                    'context': text[max(0, ent.start_char-50):ent.end_char+50],
                    'confidence': self._calculate_entity_confidence(ent)
                }
                entities.append(entity_info)
        
        return entities
    
    def extract_relationships_from_chunk(self, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract relationships between entities in a text chunk.
        
        Args:
            chunk (Dict[str, Any]): Text chunk with 'text' field
            
        Returns:
            List[Dict[str, Any]]: List of extracted relationships
        """
        text = chunk['text']
        chunk_id = chunk.get('id', 'unknown')
        
        doc = self.nlp(text)
        relationships = []
        
        # Extract entities first
        entities = self.extract_entities_from_chunk(chunk)
        entity_spans = {(ent['start'], ent['end']): ent for ent in entities}
        
        # Find relationships using dependency parsing
        for sent in doc.sents:
            sent_relationships = self._extract_sentence_relationships(sent, entity_spans, chunk_id)
            relationships.extend(sent_relationships)
        
        return relationships
    
    def _extract_sentence_relationships(self, sent, entity_spans: Dict, chunk_id: str) -> List[Dict[str, Any]]:
        """
        Extract relationships from a single sentence.
        
        Args:
            sent: spaCy sentence object
            entity_spans (Dict): Dictionary of entity spans
            chunk_id (str): Chunk identifier
            
        Returns:
            List[Dict[str, Any]]: List of relationships in this sentence
        """
        relationships = []
        
        # Find subject-verb-object triplets
        for token in sent:
            if token.dep_ == 'ROOT':
                # Find subject
                subjects = [child for child in token.children if child.dep_ in ['nsubj', 'nsubjpass']]
                # Find object
                objects = [child for child in token.children if child.dep_ in ['dobj', 'iobj', 'attr']]
                
                for subj in subjects:
                    for obj in objects:
                        relationship = self._create_relationship(subj, token, obj, entity_spans, chunk_id)
                        if relationship:
                            relationships.append(relationship)
        
        return relationships
    
    def _create_relationship(self, subj, verb, obj, entity_spans: Dict, chunk_id: str) -> Dict[str, Any]:
        """
        Create a relationship dictionary from subject-verb-object triplet.
        
        Args:
            subj: Subject token
            verb: Verb token
            obj: Object token
            entity_spans (Dict): Entity spans dictionary
            chunk_id (str): Chunk identifier
            
        Returns:
            Dict[str, Any]: Relationship dictionary or None
        """
        # Find entity for subject
        subj_entity = self._find_entity_for_token(subj, entity_spans)
        obj_entity = self._find_entity_for_token(obj, entity_spans)
        
        if subj_entity and obj_entity:
            relationship = {
                'subject': subj_entity['text'],
                'subject_label': subj_entity['label'],
                'predicate': verb.lemma_,
                'object': obj_entity['text'],
                'object_label': obj_entity['label'],
                'chunk_id': chunk_id,
                'confidence': self._calculate_relationship_confidence(subj, verb, obj)
            }
            return relationship
        
        return None
    
    def _find_entity_for_token(self, token, entity_spans: Dict) -> Dict[str, Any]:
        """
        Find the entity that contains this token.
        
        Args:
            token: spaCy token
            entity_spans (Dict): Entity spans dictionary
            
        Returns:
            Dict[str, Any]: Entity dictionary or None
        """
        for (start, end), entity in entity_spans.items():
            if token.idx >= start and token.idx + len(token.text) <= end:
                return entity
        return None
    
    def _calculate_entity_confidence(self, ent) -> float:
        """
        Calculate confidence score for an entity.
        
        Args:
            ent: spaCy entity
            
        Returns:
            float: Confidence score between 0 and 1
        """
        # Base confidence on entity type and length
        type_confidence = {
            'PERSON': 0.9,
            'ORG': 0.8,
            'GPE': 0.8,
            'NORP': 0.7,
            'EVENT': 0.6,
            'WORK_OF_ART': 0.6,
            'LAW': 0.7,
            'DATE': 0.5,
            'TIME': 0.5,
            'PERCENT': 0.4,
            'MONEY': 0.4,
            'QUANTITY': 0.4
        }
        
        base_confidence = type_confidence.get(ent.label_, 0.5)
        
        # Adjust based on length (longer entities are often more specific)
        length_factor = min(1.0, len(ent.text) / 10.0)
        
        return base_confidence * (0.7 + 0.3 * length_factor)
    
    def _calculate_relationship_confidence(self, subj, verb, obj) -> float:
        """
        Calculate confidence score for a relationship.
        
        Args:
            subj: Subject token
            verb: Verb token
            obj: Object token
            
        Returns:
            float: Confidence score between 0 and 1
        """
        # Base confidence on dependency parsing confidence
        base_confidence = 0.7
        
        # Adjust based on verb specificity
        if verb.lemma_ in ['be', 'have', 'do']:
            verb_factor = 0.5  # Common verbs are less specific
        else:
            verb_factor = 0.8  # More specific verbs
        
        # Adjust based on distance between entities
        distance = abs(obj.i - subj.i)
        distance_factor = max(0.3, 1.0 - (distance / 20.0))
        
        return base_confidence * verb_factor * distance_factor
    
    def filter_entities_by_frequency(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Filter entities by minimum frequency requirement.
        
        Args:
            entities (List[Dict[str, Any]]): List of all entities
            
        Returns:
            List[Dict[str, Any]]: Filtered entities
        """
        entity_counts = Counter([ent['text'].lower() for ent in entities])
        
        filtered_entities = [
            ent for ent in entities
            if entity_counts[ent['text'].lower()] >= self.min_entity_frequency
        ]
        
        logger.info(f"Filtered {len(entities)} entities down to {len(filtered_entities)} "
                   f"using minimum frequency {self.min_entity_frequency}")
        
        return filtered_entities
    
    def extract_from_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Extract entities and relationships from multiple chunks.
        
        Args:
            chunks (List[Dict[str, Any]]): List of text chunks
            
        Returns:
            Dict[str, Any]: Dictionary with entities and relationships
        """
        logger.info(f"Extracting entities and relationships from {len(chunks)} chunks")
        
        all_entities = []
        all_relationships = []
        
        for chunk in chunks:
            chunk_entities = self.extract_entities_from_chunk(chunk)
            chunk_relationships = self.extract_relationships_from_chunk(chunk)
            
            all_entities.extend(chunk_entities)
            all_relationships.extend(chunk_relationships)
        
        # Filter entities by frequency
        filtered_entities = self.filter_entities_by_frequency(all_entities)
        
        # Create entity lookup for relationship filtering
        entity_texts = {ent['text'].lower() for ent in filtered_entities}
        
        # Filter relationships to only include those with filtered entities
        filtered_relationships = [
            rel for rel in all_relationships
            if (rel['subject'].lower() in entity_texts and 
                rel['object'].lower() in entity_texts)
        ]
        
        logger.info(f"Extracted {len(filtered_entities)} entities and {len(filtered_relationships)} relationships")
        
        return {
            'entities': filtered_entities,
            'relationships': filtered_relationships,
            'metadata': {
                'total_chunks': len(chunks),
                'spacy_model': self.spacy_model,
                'min_entity_frequency': self.min_entity_frequency
            }
        }
    
    def get_entity_statistics(self, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about extracted entities.
        
        Args:
            entities (List[Dict[str, Any]]): List of entities
            
        Returns:
            Dict[str, Any]: Statistics dictionary
        """
        if not entities:
            return {}
        
        entity_types = Counter([ent['label'] for ent in entities])
        entity_texts = [ent['text'] for ent in entities]
        unique_entities = set(entity_texts)
        
        stats = {
            'total_entities': len(entities),
            'unique_entities': len(unique_entities),
            'entity_types': dict(entity_types),
            'most_common_entities': Counter(entity_texts).most_common(10),
            'avg_entity_length': np.mean([len(ent['text']) for ent in entities])
        }
        
        return stats
