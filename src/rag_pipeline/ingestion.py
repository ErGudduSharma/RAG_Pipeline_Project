import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

class DataIngestor:
    def __init__(self, data_path: str = "data/raw"):
        self.data_path = data_path

    def load_document(self, file_path: str) -> list[Document]:
        """Loads a single document and returns a list of Langchain Document objects."""
        
        print(f"Loading document: {file_path}")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Based on file extension, choose the correct loader
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()

        if ext == ".pdf":
           
            loader = PyPDFLoader(file_path)

        elif ext in [".txt", ".md", ".csv"]:
            
            loader = TextLoader(file_path, encoding="utf-8")

        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        documents = loader.load()

        print(f"Successfully loaded {len(documents)} page(s) / section(s).")

        return documents
