import streamlit as st
import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from transformers import pipeline

st.set_page_config(page_title="Private PDF AI", page_icon="📚")

# 1. Initialize Models (Cached so they only load once)
@st.cache_resource(show_spinner=False)
def load_ai_models():
    # The Embedding Engine (converts text to numbers)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # The Generator Engine (reads the retrieved text and answers the question)
    llm_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", max_length=512)
    llm = HuggingFacePipeline(pipeline=llm_pipeline)
    
    return embeddings, llm

# 2. Process the Document (Cached based on file bytes so we don't rebuild the database on every click)
@st.cache_resource(show_spinner=False)
def process_document(file_bytes, _embeddings):
    # Save the uploaded file to a temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        pdf_path = tmp_file.name
        
    try:
        # A. Load the PDF
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        
        # B. Chop it into manageable 1000-character chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        
        # C. Convert to vectors and store in FAISS database
        vectorstore = FAISS.from_documents(documents=splits, embedding=_embeddings)
        return vectorstore
    finally:
        # Clean up the temporary file
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

# Build the UI
st.title("📚 Enterprise RAG: Chat with your PDF")
st.markdown("This tool runs **100% locally**. Upload a PDF document, and the system will slice it into a vector database, and use a local LLM to answer your questions based *only* on the document.")

with st.spinner("Loading AI Models into memory (this takes a minute on the first run)..."):
    embeddings, llm = load_ai_models()

# File Uploader
uploaded_file = st.file_uploader("Upload a PDF document to begin", type="pdf")

if uploaded_file is not None:
    with st.spinner("Slicing PDF and building Vector Database..."):
        file_bytes = uploaded_file.getvalue()
        vectorstore = process_document(file_bytes, embeddings)
        
    st.success(f"✅ Document **{uploaded_file.name}** processed and indexed! The AI is ready.")
    
    # 3. Create the RAG Chain
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # Grab the top 3 most relevant paragraphs
    
    system_prompt = (
        "You are a helpful assistant. Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. Keep the answer concise.\n\n"
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # 4. Chat Interface
    user_query = st.text_input("Ask a question about your document:")
    
    if st.button("Search Document"):
        if user_query:
            with st.spinner("Searching vector database and generating answer..."):
                # Run the query through the RAG pipeline
                response = rag_chain.invoke({"input": user_query})
                
                st.markdown("### Answer:")
                st.info(response["answer"])
                
                # Show receipts: display exactly which paragraphs the AI read to get the answer
                with st.expander("View Source Documents"):
                    for i, doc in enumerate(response["context"]):
                        st.write(f"**Source {i+1} (Page {doc.metadata.get('page', 'Unknown')}):**")
                        st.caption(doc.page_content)
        else:
            st.warning("Please enter a question first.")
else:
    st.info("👆 Please upload a PDF file to start asking questions.")