from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import os

class VectorStoreManager:
    def __init__(self, persist_directory: str = "data/faiss_index"):
        self.persist_directory = persist_directory
        
        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2-preview")

    def create_or_update(self, documents: list[Document]):
        """Creates or updates a FAISS vector store with Gemini embeddings"""

        print(f"Embedding {len(documents)} chunks using Gemini and saving to FAISS index at {self.persist_directory}...")
        
        vector_store = FAISS.from_documents(documents, self.embeddings)

        vector_store.save_local(self.persist_directory)
        
        print("Vector store successfully updated and saved.")

    def get_retriever(self, search_kwargs=None):
        """Loads an existing store and returns a LangChain retriever"""
        if search_kwargs is None:
            search_kwargs = {"k": 5}
            
        if not os.path.exists(self.persist_directory):
            raise FileNotFoundError("FAISS DB not found. Run --ingest first to populate the vector store.")

        # Load from disk (allow_dangerous_deserialization is required natively by FAISS in Langchain >=0.1)
        db = FAISS.load_local(self.persist_directory, self.embeddings, allow_dangerous_deserialization=True)

        return db.as_retriever(search_kwargs=search_kwargs)
