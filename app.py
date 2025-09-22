import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline

st.set_page_config(page_title="Chat with Documents", layout="wide")
st.title("📄 Chat with Your Documents using a Local AI")

# --- Model and Tokenizer Loading ---
# Use Streamlit's caching to load the model only once.
@st.cache_resource
def get_model_and_tokenizer():
    st.write("Loading local AI model (GPT-2)... Please wait.")
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return model, tokenizer

model, tokenizer = get_model_and_tokenizer()

# --- File Uploader and Processing ---
uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")

if uploaded_file:
    # Save the uploaded file to a temporary location
    temp_dir = "temp"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
    file_path = os.path.join(temp_dir, uploaded_file.name)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner(f"Processing {uploaded_file.name}..."):
        # 1. Load the document
        loader = PyPDFLoader(file_path)
        pages = loader.load()

        # 2. Split the text into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(pages)

        # 3. Create embeddings and vector store
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_store = Chroma.from_documents(documents=chunks, embedding=embedding_model)

        # 4. Create the Q&A chain
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=100,
            pad_token_id=tokenizer.eos_token_id
        )
        llm = HuggingFacePipeline(pipeline=pipe)
        
        retriever = vector_store.as_retriever()
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever
        )
        
        st.success("Document processed! You can now ask questions.")

    # --- Q&A Section ---
    st.header("Ask a Question")
    question = st.text_input("Enter your question about the document:")

    if st.button("Get Answer"):
        if question:
            with st.spinner("Thinking..."):
                response = qa_chain.invoke(question)
                st.write("### Answer")
                st.write(response["result"])
        else:
            st.warning("Please enter a question.")
else:
    st.info("Please upload a PDF to begin.")