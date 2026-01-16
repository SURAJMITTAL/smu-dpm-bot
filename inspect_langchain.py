import langchain
import os
print(f"Langchain file: {langchain.__file__}")
print(f"Langchain path: {langchain.__path__}")

try:
    from langchain import chains
    print("Imported langchain.chains successfully")
    if hasattr(chains, 'RetrievalQA'):
        print("RetrievalQA found in chains")
    else:
        print("RetrievalQA NOT found in chains")
except ImportError as e:
    print(f"Failed to import langchain.chains: {e}")
except Exception as e:
    print(f"Error: {e}")
