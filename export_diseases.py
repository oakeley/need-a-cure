"""
Export all disease node names from knowledge graph
"""

from src.rag.knowledge_graph import KnowledgeGraph
import re

kg = KnowledgeGraph("rag_database.db")

print("Extracting disease nodes...")
disease_nodes = kg.find_nodes_by_type('Disease')

print(f"Found {len(disease_nodes)} disease nodes")

# Filter for real disease names (not ontology codes)
def is_real_disease_name(name):
    """Check if name is a real disease name vs an ontology code"""
    # Exclude HP: codes (Human Phenotype Ontology)
    if name.startswith('HP:'):
        return False
    # Exclude DOID: codes (Disease Ontology)
    if name.startswith('DOID:'):
        return False
    # Exclude UMLS codes (C followed by 7 digits)
    if re.match(r'^C\d{7}$', name):
        return False
    # Exclude pure numbers
    if re.match(r'^\d+$', name):
        return False
    # Exclude other ontology patterns
    if re.match(r'^[A-Z]+:\d+$', name):
        return False
    return True

real_diseases = [d for d in disease_nodes if is_real_disease_name(d)]
ontology_codes = [d for d in disease_nodes if not is_real_disease_name(d)]

print(f"Real disease names: {len(real_diseases)}")
print(f"Ontology codes: {len(ontology_codes)}")

with open('disease.lst', 'w') as f:
    for disease_id in sorted(real_diseases):
        f.write(f"{disease_id}\n")

with open('disease_ontology_codes.lst', 'w') as f:
    for disease_id in sorted(ontology_codes):
        f.write(f"{disease_id}\n")

print(f"Exported {len(real_diseases)} real disease names to disease.lst")
print(f"Exported {len(ontology_codes)} ontology codes to disease_ontology_codes.lst")
