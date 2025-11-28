"""
Text tokenization module
Handles tokenization, stopword removal, lemmatization for knowledge graph
"""

import spacy
import hashlib
import logging
from typing import List, Dict, Set
from collections import Counter


logger = logging.getLogger(__name__)


class TextTokenizer:
    """Tokenizes text into canonical word forms for knowledge graph"""

    def __init__(self, language_model="en_core_web_sm"):
        """
        Initialize text tokenizer with spaCy model

        Args:
            language_model: spaCy language model to load
        """
        try:
            self.nlp = spacy.load(language_model)
        except OSError:
            logger.warning(f"Model {language_model} not found, downloading...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", language_model])
            self.nlp = spacy.load(language_model)

        self.stop_words = self.nlp.Defaults.stop_words

        logger.info(f"Initialized TextTokenizer with {language_model}")

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into lemmatized words without stopwords

        Args:
            text: Input text to tokenize

        Returns:
            List of lemmatized tokens
        """
        if not text or not isinstance(text, str):
            return []

        doc = self.nlp(text.lower())
        tokens = []

        for token in doc:
            if not token.is_alpha:
                continue
            if token.lemma_ in self.stop_words:
                continue
            if len(token.lemma_) < 2:
                continue

            tokens.append(token.lemma_)

        return tokens

    def tokenize_with_counts(self, text: str) -> Dict[str, int]:
        """
        Tokenize text and return word counts

        Args:
            text: Input text to tokenize

        Returns:
            Dictionary mapping lemma to count
        """
        tokens = self.tokenize(text)
        return dict(Counter(tokens))

    def hash_term(self, term: str) -> str:
        """
        Generate hash for a term

        Args:
            term: Term to hash

        Returns:
            MD5 hash of term
        """
        return hashlib.md5(term.encode('utf-8')).hexdigest()

    def extract_tokens_from_field(self, field_value) -> List[Dict[str, any]]:
        """
        Extract tokens from a field value with metadata

        Args:
            field_value: Field value to tokenize (any type)

        Returns:
            List of token dictionaries with lemma, token, hash, count
        """
        text = str(field_value)
        token_counts = self.tokenize_with_counts(text)

        result = []
        for lemma, count in token_counts.items():
            result.append({
                'lemma': lemma,
                'token': lemma,
                'hash': self.hash_term(lemma),
                'count': count
            })

        return result

    def is_stopword(self, word: str) -> bool:
        """
        Check if word is a stopword

        Args:
            word: Word to check

        Returns:
            True if word is stopword
        """
        return word.lower() in self.stop_words

    def add_custom_stopwords(self, words: Set[str]):
        """
        Add custom stopwords to filter

        Args:
            words: Set of custom stopwords to add
        """
        self.stop_words.update(words)
        logger.info(f"Added {len(words)} custom stopwords")

    def remove_custom_stopwords(self, words: Set[str]):
        """
        Remove custom stopwords from filter

        Args:
            words: Set of words to remove from stopwords
        """
        self.stop_words.difference_update(words)
        logger.info(f"Removed {len(words)} custom stopwords")
