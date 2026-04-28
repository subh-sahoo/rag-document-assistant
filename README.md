# Enterprise Document RAG System 📚

A powerful, 100% local, private AI application that allows you to upload any dense, multipage PDF document and chat with it. The system dynamically slices the text into embeddings, stores them in a local Vector Database, and uses a local Large Language Model to accurately answer your questions based *strictly* on the provided context.

## 🚀 Features

- **Dynamic PDF Upload:** Easily upload any PDF document directly through the user interface.
- **Privacy-First:** The system runs completely locally on your hardware. Your confidential documents are never sent to external servers or third-party APIs.
- **Intelligent Context Retrieval:** Employs advanced Retrieval-Augmented Generation (RAG) to fetch only the most relevant paragraphs from your document to form accurate answers.
- **Source Verification:** The chat interface displays exactly which paragraphs the AI read to answer your question, ensuring transparency and reducing hallucinations.

## 🛠️ Tech Stack

- **[Streamlit](https://streamlit.io/):** For building the interactive, easy-to-use frontend UI.
- **[LangChain](https://python.langchain.com/):** The industry-standard framework orchestration for linking the document loader, text splitters, embeddings, and the LLM chains together.
- **[Hugging Face (Sentence Transformers)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2):** `all-MiniLM-L6-v2` is used to convert English text into mathematical vectors locally.
- **[Google FLAN-T5 Base](https://huggingface.co/google/flan-t5-base):** A local Text-to-Text Generative Model used to read the retrieved context and answer your questions.
- **[FAISS](https://faiss.ai/):** Meta's ultra-fast, local vector database for searching through text embeddings efficiently.

## 💻 How to Run Locally

1. **Activate your virtual environment:**
   ```bash
   source venv/bin/activate
   ```

2. **Start the Application:**
   Run the Streamlit application using the following command:
   ```bash
   streamlit run app.py
   ```

3. **Access the Web App:**
   Open your browser and navigate to `http://localhost:8502` (or the port specified by Streamlit in the terminal).

## 💡 Usage Guide

1. Click on the **Upload a PDF document to begin** area.
2. Select your desired PDF document.
3. Wait for the system to process, slice, and index the document (the AI models may take a minute to load on the very first run).
4. Once you see the success message, type your question in the text box and click **Search Document**!
