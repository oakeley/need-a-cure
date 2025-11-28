import os
from neo4j import GraphDatabase

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

def check_graph():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    with driver.session() as session:
        print("Counting nodes...")
        for label in ["DataSource", "Record", "DataField", "Word"]:
            count = session.run(f"MATCH (n:{label}) RETURN count(n) as c").single()["c"]
            print(f"  {label}: {count}")
            
        print("Counting edges...")
        count = session.run("MATCH ()-[r:CONTAINS_WORD]->() RETURN count(r) as c").single()["c"]
        print(f"  CONTAINS_WORD: {count}")
        
        print("Checking for orphans...")
        orphans = session.run("MATCH (w:Word) WHERE NOT (w)<-[:CONTAINS_WORD]-() RETURN count(w) as c").single()["c"]
        print(f"  Orphan Words: {orphans}")
        
    driver.close()

if __name__ == "__main__":
    check_graph()
