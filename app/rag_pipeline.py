from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


def load_vector_store():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = FAISS.load_local(
        "faiss_index", 
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("Vector store loaded successfully")
    return vector_store

def build_rag_chain(vector_store):
    llm = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question based only on the context below:\n\n{context}"),
        ("human", "{input}")
    ])
    
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    chain = create_retrieval_chain(retriever, combine_docs_chain)
    
    return chain

def answer_question(chain, question: str):
    result = chain.invoke({"input": question})
    
    answer = result["answer"]
    source_docs = result["context"]
    
    print(f"\nQuestion: {question}")
    print(f"\nAnswer: {answer}")
    print("\nSources:")
    for i, doc in enumerate(source_docs):
        print(f"  Chunk {i+1} (page {doc.metadata['page']}): {doc.page_content[:100]}...")
    
    return answer, source_docs

if __name__ == "__main__":
    vector_store = load_vector_store()
    chain = build_rag_chain(vector_store)
    
    print("\nRAG Document Q&A, type 'exit' to quit\n")
    while True:
        question = input("Ask a question: ")
        if question.lower() == "exit":
            print("Goodbye Vida ;)")
            break
        answer, sources = answer_question(chain, question)
        print("\n" + "="*50 + "\n")