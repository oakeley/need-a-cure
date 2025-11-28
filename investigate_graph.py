"""
Investigate knowledge graph structure and connections
"""

from src.rag.knowledge_graph import KnowledgeGraph
import networkx as nx

kg = KnowledgeGraph("rag_database.db")

print("=== KNOWLEDGE GRAPH INVESTIGATION ===\n")

# Get statistics
stats = kg.get_statistics()
print(f"Total nodes: {stats['num_nodes']}")
print(f"Total edges: {stats['num_edges']}")
print(f"\nNode types:")
for node_type, count in stats['node_types'].items():
    print(f"  {node_type}: {count}")

# Find diabetes-related disease nodes
print("\n=== DIABETES DISEASE NODES ===")
diabetes_nodes = [node for node in kg.graph.nodes() if 'diabetes' in str(node).lower()]
print(f"Found {len(diabetes_nodes)} diabetes-related nodes")
for node in diabetes_nodes[:10]:
    node_data = kg.get_node(node)
    neighbors = list(kg.graph.successors(node))
    predecessors = list(kg.graph.predecessors(node))
    print(f"\n  {node}")
    print(f"    Type: {node_data.get('node_type')}")
    print(f"    Out-edges: {len(neighbors)}")
    print(f"    In-edges: {len(predecessors)}")
    if neighbors:
        print(f"    Sample neighbors: {neighbors[:3]}")

# Check disease nodes from drug data
print("\n=== SAMPLE DISEASE NODES (from different sources) ===")
disease_nodes = [node for node, data in kg.graph.nodes(data=True)
                if data.get('node_type') == 'Disease']
print(f"Total Disease nodes: {len(disease_nodes)}")

# Sample from different patterns
for node in disease_nodes[:20]:
    node_data = kg.get_node(node)
    neighbors = list(kg.graph.successors(node))
    predecessors = list(kg.graph.predecessors(node))
    print(f"\n  {node}")
    print(f"    Source: {node_data.get('source', 'unknown')}")
    print(f"    Out-edges: {len(neighbors)}")
    print(f"    In-edges: {len(predecessors)}")

# Check what nodes connect TO diseases
print("\n=== NODES CONNECTING TO DISEASES ===")
disease_connections = {}
for node in disease_nodes[:100]:
    predecessors = list(kg.graph.predecessors(node))
    for pred in predecessors:
        pred_type = kg.get_node(pred).get('node_type', 'unknown')
        disease_connections[pred_type] = disease_connections.get(pred_type, 0) + 1

print("Connection counts by node type:")
for node_type, count in sorted(disease_connections.items(), key=lambda x: -x[1]):
    print(f"  {node_type}: {count}")

# Check clinical trial connections
print("\n=== CLINICAL TRIAL SAMPLE ===")
trial_nodes = [node for node, data in kg.graph.nodes(data=True)
              if data.get('node_type') == 'ClinicalTrial']
print(f"Total ClinicalTrial nodes: {len(trial_nodes)}")

for node in trial_nodes[:5]:
    node_data = kg.get_node(node)
    neighbors = list(kg.graph.successors(node))
    print(f"\n  {node}")
    print(f"    Title: {node_data.get('title', '')[:60]}")
    print(f"    Connections: {len(neighbors)}")
    if neighbors:
        for neighbor in neighbors[:3]:
            neighbor_data = kg.get_node(neighbor)
            print(f"      -> {neighbor} ({neighbor_data.get('node_type')})")

# Check drug nodes
print("\n=== DRUG NODE SAMPLE ===")
drug_nodes = [node for node, data in kg.graph.nodes(data=True)
             if data.get('node_type') == 'Drug']
print(f"Total Drug nodes: {len(drug_nodes)}")

for node in drug_nodes[:5]:
    node_data = kg.get_node(node)
    neighbors = list(kg.graph.successors(node))
    print(f"\n  {node}")
    print(f"    Source: {node_data.get('source', 'unknown')}")
    print(f"    Connections: {len(neighbors)}")
    if neighbors:
        for neighbor in neighbors[:3]:
            neighbor_data = kg.get_node(neighbor)
            edge_data = kg.graph.get_edge_data(node, neighbor)
            edge_types = [v.get('edge_type') for v in edge_data.values()]
            print(f"      -> {neighbor} ({neighbor_data.get('node_type')}) [{edge_types[0]}]")
