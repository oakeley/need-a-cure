
import sys
import os
from src.rag.knowledge_graph import KnowledgeGraph

def check_disease():
    kg = KnowledgeGraph("rag_database.db")
    print(f"Total nodes: {len(kg.graph.nodes)}")
    
    diseases = [n for n, attr in kg.graph.nodes(data=True) if attr.get('node_type') == 'Disease']
    print(f"Total disease nodes: {len(diseases)}")
    
    diabetes_nodes = [n for n in diseases if 'diabetes' in str(n).lower()]
    print(f"Nodes with 'diabetes' in ID: {diabetes_nodes}")
    
    diabetes_names = [n for n, attr in kg.graph.nodes(data=True) 
                      if attr.get('node_type') == 'Disease' and 'diabetes' in str(attr.get('name', '')).lower()]
    print(f"Nodes with 'diabetes' in Name: {diabetes_names}")

    # Print a few sample disease nodes to see the format
    print("\nSample Disease Nodes:")
    for n in diseases[:5]:
        print(f"ID: {n}, Attrs: {kg.graph.nodes[n]}")

if __name__ == "__main__":
    check_disease()
