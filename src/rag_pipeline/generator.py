from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def create_rag_chain(retriever):
    """Creates a conversational RAG chain with Gemini 2.5 Flash for free usage."""
    
    # Initialize the LLM (Gemini 1.5 Flash)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    
    # Define a prompt template that supports Chat History
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the following context to answer the user's question. If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\nCONTEXT:\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{question}"),
    ])

    # Function to format retrieved LangChain documents into a single string
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Build the RAG chain pipeline
    rag_chain = (
        RunnablePassthrough.assign(context=(lambda x: format_docs(retriever.invoke(x["question"]))))
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain
