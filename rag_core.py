# rag_core.py

import os
from io import BytesIO # Needed to handle file content in memory
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

# --- RAG UTILITY FUNCTIONS (Directly from your app.py, with slight adjustment for in-memory files) ---

def get_pdf_text(pdf_file_path):
    """
    Extracts text from a single PDF file given its local path or BytesIO object.
    We assume the Telegram bot downloads the file to a BytesIO or a temporary path.
    """
    text = ""
    # We will assume a file path is passed here, as it's common for large files.
    # If using BytesIO, you would use PdfReader(file_object)
    
    # For Telegram deployment, the file is usually downloaded to a temporary local path.
    # Let's adjust to read the file from the provided path.
    pdf_reader = PdfReader(pdf_file_path)
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def get_text_chunks(text):
    """
    Splits the extracted text into chunks.
    (Using chunk settings inferred from your app.py)
    """
    # Note: Removed 'model_name' argument as it seems to only affect chunking size
    # which is now hardcoded based on your app.py: chunk_size=100, chunk_overlap=100
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200) 
    chunks = text_splitter.split_text(text)
    return chunks


def get_vector_store(text_chunks):
    """
    Creates and returns a FAISS vector store using HuggingFace embeddings.
    """
    # Based on your app.py snippet: "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vector_store

# --- CONVERSATION/QA CHAIN LOGIC ---

def get_conversation_chain(api_key):
    """
    Sets up the conversational QA chain using Gemini-Pro.
    """
    # 1. Setup LLM
    # Assumes your API key for Gemini is passed
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
        
    llm = ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=api_key)

    # 2. Setup Prompt Template (Use a standard RAG prompt for simplicity)
    # You should use the exact prompt from your original code if possible.
    prompt_template = """
    Answer the user's question only based on the provided context. 
    If the answer is not in the context, clearly state that you cannot find the answer in the provided documents.
    
    Context:
    {context}
    
    Question:
    {question}
    
    Answer:
    """
    
    # 3. Create the Chain
    # We use load_qa_chain for simplicity in this transition
    chain = load_qa_chain(
        llm=llm, 
        chain_type="stuff",
        prompt=PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    )
    
    # In a real-world scenario, you might want to wrap this in a ConversationalRetrievalChain 
    # to handle chat history more easily, but for now, we'll keep it simple to match your original structure.
    return chain

def process_user_query(user_question, vector_store, chain):
    """
    Performs the similarity search and calls the QA chain.
    """
    # 1. Retrieve relevant documents (chunks)
    docs = vector_store.similarity_search(user_question)
    
    # 2. Invoke the chain
    response = chain(
        {"input_documents": docs, "question": user_question}, 
        return_only_outputs=True
    )
    
    return response["output_text"]