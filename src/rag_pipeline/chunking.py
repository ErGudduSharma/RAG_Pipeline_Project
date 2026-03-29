from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class DocumentChunker:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True
        )

    def split_documents(self, documents: list[Document]) -> list[Document]:

        print(f"Splitting {len(documents)} document(s) into chunks...")

        chunks = self.text_splitter.split_documents(documents)

        print(f"Produced {len(chunks)} chunks.")
        
        return chunks
