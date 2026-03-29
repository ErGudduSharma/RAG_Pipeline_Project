import argparse
import os
from src.rag_pipeline.config import load_config
from src.rag_pipeline.ingestion import DataIngestor
from src.rag_pipeline.chunking import DocumentChunker
from src.rag_pipeline.vectorstore import VectorStoreManager
from src.rag_pipeline.generator import create_rag_chain
from langchain_core.messages import HumanMessage, AIMessage

def ingest_pipeline(file_path: str):
    print(f"--- Start Ingestion Pipeline: {file_path} ---")
    
    # Ensure config loads (API keys etc)
    load_config()

    # 1. Read document
    ingestor = DataIngestor()
    docs = ingestor.load_document(file_path)

    # 2. Chunk text
    chunker = DocumentChunker()
    chunks = chunker.split_documents(docs)

    # 3. Create embeddings and persist to FAISS
    vsm = VectorStoreManager()
    vsm.create_or_update(chunks)
    
    print("--- Ingestion Completed Successfully ---")


def chat_mode():
    print("--- Entering One-To-One Chat Mode (Type 'exit' to quit) ---")
    load_config()

    # Connect to the local vector store and load retriever
    vsm = VectorStoreManager()
    try:
        retriever = vsm.get_retriever(search_kwargs={"k": 5})
    except FileNotFoundError:
        print("Vector store not found. Please run --ingest first.")
        return

    # Initialize the conversational RAG chain
    rag_chain = create_rag_chain(retriever)
    
    chat_history = []
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Goodbye!")
            break
        
        if not user_input.strip():
            continue

        print("\nAI is thinking...")
        try:
            response = rag_chain.invoke({
                "question": user_input,
                "chat_history": chat_history
            })
        except Exception as e:
            print(f"Error occurred: {str(e)}")
            continue
        
        print(f"\nAI: {response}")
        
        # Update session history
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response))


def generate_pipeline(question: str):
    print("--- Start Query Pipeline ---")
    load_config()

    # Connect to the local vector store and load retriever
    vsm = VectorStoreManager()
    retriever = vsm.get_retriever(search_kwargs={"k": 5})
    
    # Initialize inference pipeline
    rag_chain = create_rag_chain(retriever)
    
    print("\n[AI is generating response...]")
    response = rag_chain.invoke({"question": question, "chat_history": []})
    
    print("\n--- ANSWER ---")
    print(response)
    print("--------------\n")


def main():
    parser = argparse.ArgumentParser(description="A Conversational MLOps RAG Pipeline with GPT-4")
    parser.add_argument("--ingest", type=str, help="Ingest a given PDF or text file into the Pipeline's Vector DB")
    parser.add_argument("--ask", type=str, help="Ask a one-off question against the embedded document context")
    parser.add_argument("--chat", action="store_true", help="Enter interactive one-to-one conversation mode")

    args = parser.parse_args()

    # Ensure required data directories exist
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/faiss_index", exist_ok=True)

    if args.ingest:
        ingest_pipeline(args.ingest)
    elif args.chat:
        chat_mode()
    elif args.ask:
        generate_pipeline(args.ask)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
