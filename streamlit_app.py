import os
import streamlit as st
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
import re

# --- CONFIG ---
INDEX_NAME = st.secrets["INDEX_NAME"]
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]
PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]

# --- INIT ---
pinecone = Pinecone(api_key=PINECONE_API_KEY)
index = pinecone.Index(INDEX_NAME)
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY, model="text-embedding-3-large")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# --- Streamlit UI ---
st.set_page_config(page_title="Prebuilt Demo", layout="centered")
st.title("Pellar - Prebuilt Demo")

st.info("Connected to prebuilt-demo index. Ask questions about the embedded documents!")

# Query input
query = st.text_input("Ask a question about the documents", placeholder="e.g., What is the main topic?")

if query:
    with st.spinner("Searching for answer..."):
        query_vec = embeddings.embed_query(query)
        results = index.query(vector=query_vec, top_k=2, include_metadata=True)
    with st.spinner("Summarizing findings..."):
        llm_response = llm.invoke(f"Answer the following question: {query} using the following context: {results['matches'][0]['metadata']['text']}")
        tabAnswer, tabContext = st.tabs(["Answer", "Context"])
        
        with tabAnswer:
            if llm_response.content:
                st.markdown("### Answer")
                st.markdown(llm_response.content)
            else:
                st.error("No answer found. Try rephrasing your question.")
        
        with tabContext:
            if results['matches']:
                match_number = 0
                for match in results['matches']:
                    match_number += 1
                    score = match['score']
                    raw_text = match['metadata']['text']
                    
                    st.markdown(f"### Match {match_number}")
                    st.markdown(f"**Relevance Score:** {score:.3f}")
                    st.markdown(f"**Relevant Text:**")
                    st.markdown(f"> {raw_text}")
                    st.markdown("---")
            else:
                st.error("No relevant matches found. Try rephrasing your question.")
        
st.markdown("---")
st.caption("Pellar 2025")
