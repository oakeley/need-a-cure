import os
from neo4j import GraphDatabase

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

def find_orphans():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    with driver.session() as session:
        print("Finding words with low degree...")
        result = session.run("""
            MATCH (w:Word)
            OPTIONAL MATCH (w)<-[r:CONTAINS_WORD]-()
            WITH w, count(r) as degree
            WHERE degree < 2
            RETURN w.lemma, degree
            LIMIT 20
        """)
        
        print("Sample low-degree words:")
        for record in result:
            print(f"  {record['w.lemma']}: {record['degree']}")
            
    driver.close()

if __name__ == "__main__":
    find_orphans()
