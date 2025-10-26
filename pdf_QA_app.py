import streamlit as st
import os

# --- Set API key ---
API_KEY = os.environ["MISTRAL_API_KEY"] 

# --- Imports ---
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_classic.chains import RetrievalQA

# --- Streamlit UI ---
st.set_page_config(page_title="📘 PDF Q&A with Mistral", layout="centered")
st.title("📘 Chat with Your PDF (Mistral + LangChain)")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    with st.spinner("Processing PDF..."):
        # Save temporary file
        pdf_path = f"./temp.pdf"
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Load and split the PDF
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = splitter.split_documents(pages)

        # Convert to embeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-V2")

        # Save embeddings into FAISS
        db = FAISS.from_documents(docs, embeddings)

        # Connect to Mistral LLM
        llm = ChatMistralAI(model="open-mistral-7b", api_key=API_KEY)

        # Create the QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=db.as_retriever(),
        )

        st.success("✅ PDF processed successfully!")

        # Ask questions
        query = st.text_input("Ask a question about the PDF:")

        if st.button("Ask"):
            if query.strip():
                with st.spinner("Generating answer..."):
                    result = qa_chain.invoke({"query": query})
                    st.markdown("### 🧠 Answer:")
                    st.write(result["result"])
            else:
                st.warning("Please enter a question.")
