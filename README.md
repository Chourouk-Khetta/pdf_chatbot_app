# 📘 PDF Q&A Chatbot (LangChain + Mistral + Streamlit)

A Streamlit-based web app that allows you to **upload a PDF**, process its contents into embeddings using **LangChain + FAISS**, and then **ask natural language questions** answered by the **Mistral LLM**.

---

## 🚀 Features
- 📄 Upload any PDF document
- ✂️ Automatically split the text into chunks
- 🧠 Generate embeddings using `sentence-transformers/all-MiniLM-L6-V2`
- 💬 Ask questions about your document using Mistral (`open-mistral-7b`)
- ⚡ Powered by LangChain, FAISS, and Streamlit
- 🔐 Secure API key handling using GitHub Codespaces secrets

---

## 🧩 Tech Stack
- **Frontend:** Streamlit
- **LLM:** Mistral (via `langchain_mistralai`)
- **Embeddings:** HuggingFace (`sentence-transformers`)
- **Vector DB:** FAISS
- **Framework:** LangChain

