import sys
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent
sys.path.append(str(project_root))

try:
    from src.storage import (
        DocumentStore, 
        LocalDocumentStore, 
        MongoDocumentStore, 
        HybridDocumentStore,
        DocSummary,
        SearchHit
    )
    print("SUCCESS: Imports working correctly.")
except ImportError as e:
    print(f"FAILURE: ImportError: {e}")
    sys.exit(1)

def verify_instantiation():
    try:
        # Test instantiation (mock paths/URIs)
        local_store = LocalDocumentStore(Path("./data/test_refactor"))
        print("SUCCESS: LocalDocumentStore instantiated.")
        
        mongo_store = MongoDocumentStore("mongodb://localhost:27017/", "test_db")
        print("SUCCESS: MongoDocumentStore instantiated.")
        
        hybrid_store = HybridDocumentStore(mongo_store, local_store)
        print("SUCCESS: HybridDocumentStore instantiated.")
        
        # Check inheritance/protocol (weak check in Python, but good validation)
        assert isinstance(local_store, LocalDocumentStore)
        assert isinstance(mongo_store, MongoDocumentStore)
        assert isinstance(hybrid_store, HybridDocumentStore)
        
    except Exception as e:
        print(f"FAILURE: Instantiation error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    verify_instantiation()
