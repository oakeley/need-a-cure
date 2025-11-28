// Ensure uniqueness and speed
CREATE CONSTRAINT IF NOT EXISTS FOR (w:Word) REQUIRE w.lemma IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (df:DataField) REQUIRE df.id IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (r:Record) REQUIRE r.id IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (s:DataSource) REQUIRE s.id IS UNIQUE;

// Index vector-ready keys (if storing smaller embeddings as properties, optional)
CREATE INDEX IF NOT EXISTS FOR (w:Word) ON (w.hash);
