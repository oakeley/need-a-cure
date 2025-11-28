"""
Test tokenized knowledge graph implementation
Validates word-level tokenization, TF-IDF, and embedding functionality
"""

import sys
from pathlib import Path

from src.rag.tokenized_knowledge_graph import TokenizedKnowledgeGraph
from src.rag.embedding_index import EmbeddingIndex
from src.rag.text_tokenizer import TextTokenizer


def test_tokenizer():
    """Test text tokenizer functionality"""
    print("=" * 60)
    print("Testing Text Tokenizer")
    print("=" * 60)

    tokenizer = TextTokenizer()

    test_text = "Diabetes mellitus type 2 is a chronic disease characterized by high blood glucose levels."

    tokens = tokenizer.tokenize(test_text)
    print(f"Original text: {test_text}")
    print(f"Tokens: {tokens}")
    print(f"Token count: {len(tokens)}")
    print()

    token_counts = tokenizer.tokenize_with_counts(test_text)
    print(f"Token counts: {token_counts}")
    print()

    token_info = tokenizer.extract_tokens_from_field(test_text)
    print(f"Token info: {token_info}")
    print()

    return True


def test_knowledge_graph():
    """Test tokenized knowledge graph functionality"""
    print("=" * 60)
    print("Testing Tokenized Knowledge Graph")
    print("=" * 60)

    kg = TokenizedKnowledgeGraph("test_graph.db")

    kg.add_data_source("test_source", "test", name="Test Data Source")

    kg.add_record("test_record_1", "test_source", metadata="Test record 1")

    kg.add_data_field(
        field_id="test_field_1",
        record_id="test_record_1",
        field_name="description",
        raw_value="Metformin is used to treat type 2 diabetes mellitus by improving insulin sensitivity.",
        tokenize=True
    )

    kg.add_data_field(
        field_id="test_field_2",
        record_id="test_record_1",
        field_name="indication",
        raw_value="Treatment of diabetes mellitus type 2 in adults and children.",
        tokenize=True
    )

    print(f"Graph nodes: {kg.graph.number_of_nodes()}")
    print(f"Graph edges: {kg.graph.number_of_edges()}")
    print(f"Unique words: {len(kg.word_to_id)}")
    print(f"Total fields: {kg.total_fields}")
    print()

    stats = kg.get_statistics()
    print("Node types:")
    for node_type, count in stats['node_types'].items():
        print(f"  {node_type}: {count}")
    print()

    print("Calculating TF-IDF...")
    kg.calculate_tfidf()

    print("Building word co-occurrence edges...")
    kg.add_word_cooccurrence_edges()

    print(f"Graph edges after co-occurrence: {kg.graph.number_of_edges()}")
    print()

    print("Testing word search...")
    diabetes_words = kg.search_words("diabetes")
    print(f"Words matching 'diabetes': {diabetes_words}")

    if diabetes_words:
        fields = kg.find_fields_by_word(kg.id_to_word[diabetes_words[0]])
        print(f"Fields containing 'diabetes': {fields}")
    print()

    print("Saving graph...")
    kg.save()
    print("Graph saved successfully")
    print()

    print("Reloading graph...")
    kg2 = TokenizedKnowledgeGraph("test_graph.db")
    print(f"Reloaded nodes: {kg2.graph.number_of_nodes()}")
    print(f"Reloaded edges: {kg2.graph.number_of_edges()}")
    print(f"Reloaded words: {len(kg2.word_to_id)}")
    print()

    Path("test_graph.db").unlink(missing_ok=True)

    return True


def test_embedding_index():
    """Test embedding index functionality"""
    print("=" * 60)
    print("Testing Embedding Index")
    print("=" * 60)

    embedding_index = EmbeddingIndex(embedding_dim=50, use_faiss=False)

    field_texts = {
        'field_1': 'Metformin is used to treat type 2 diabetes mellitus',
        'field_2': 'Insulin therapy for diabetes management',
        'field_3': 'Cardiovascular disease risk factors include hypertension',
        'field_4': 'Type 2 diabetes and obesity correlation',
        'field_5': 'Cancer immunotherapy clinical trials'
    }

    print(f"Building embeddings for {len(field_texts)} fields...")
    embedding_index.build_tfidf_embeddings(field_texts)

    stats = embedding_index.get_statistics()
    print(f"Embedding dimension: {stats['embedding_dim']}")
    print(f"Field embeddings: {stats['num_field_embeddings']}")
    print()

    print("Testing search...")
    results = embedding_index.search("diabetes treatment", top_k=3)
    print("Query: 'diabetes treatment'")
    print("Results:")
    for field_id, score in results:
        print(f"  {field_id}: {score:.4f} - {field_texts.get(field_id, 'N/A')}")
    print()

    print("Testing search with different query...")
    results = embedding_index.search("cancer therapy", top_k=3)
    print("Query: 'cancer therapy'")
    print("Results:")
    for field_id, score in results:
        print(f"  {field_id}: {score:.4f} - {field_texts.get(field_id, 'N/A')}")
    print()

    print("Saving embedding index...")
    embedding_index.save("test_embeddings.pkl")
    print("Index saved successfully")
    print()

    print("Reloading embedding index...")
    embedding_index2 = EmbeddingIndex(use_faiss=False)
    embedding_index2.load("test_embeddings.pkl")
    print(f"Reloaded field embeddings: {len(embedding_index2.field_embeddings)}")
    print()

    Path("test_embeddings.pkl").unlink(missing_ok=True)

    return True


def main():
    """Run all tests"""
    print("\n")
    print("#" * 60)
    print("# Tokenized Knowledge Graph Test Suite")
    print("#" * 60)
    print()

    tests = [
        ("Text Tokenizer", test_tokenizer),
        ("Knowledge Graph", test_knowledge_graph),
        ("Embedding Index", test_embedding_index)
    ]

    results = []

    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success, None))
            print(f"Test '{test_name}': PASSED")
        except Exception as e:
            results.append((test_name, False, str(e)))
            print(f"Test '{test_name}': FAILED")
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()

        print()

    print("=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, success, _ in results if success)
    failed = len(results) - passed

    for test_name, success, error in results:
        status = "PASSED" if success else "FAILED"
        print(f"  {test_name}: {status}")
        if error:
            print(f"    Error: {error}")

    print()
    print(f"Total: {passed}/{len(results)} tests passed")

    if failed > 0:
        print()
        print("Some tests failed. Check errors above.")
        sys.exit(1)
    else:
        print()
        print("All tests passed!")
        sys.exit(0)


if __name__ == '__main__':
    main()
