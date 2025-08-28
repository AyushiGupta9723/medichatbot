import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation",
    temperature=0.5,
    max_new_tokens=512
)
llm=ChatHuggingFace(llm=llm)


def create_prompt_template(custom_prompt_template):
    prompt = PromptTemplate(
        template=custom_prompt_template,
        input_variables=["context", "question"]
    )
    return prompt

@st.cache_resource
def load_vector_store():
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = FAISS.load_local("vector_store/faiss_index", embedding_model, allow_dangerous_deserialization=True)
    return vector_store
db = load_vector_store()


def main():
    st.title("Ask Chatbot!")
    st.write("This is a Medibot interface. Ask your questions below.")
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt=st.chat_input("Enter your question:")
    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({'role':'user', 'content': prompt})
        
        CUSTOM_PROMPT_TEMPLATE = """
                Use the pieces of information provided in the context to answer user's question.
                If you dont know the answer, just say that you dont know, dont try to make up an answer. 
                Dont provide anything out of the given context

                Context: {context}
                Question: {question}

                Start the answer directly. No small talk please.
                """
        try:
            vectorstore=db
            if vectorstore is None:
                st.error("Failed to load the vector store")

            def create_retrieval_chain(llm, prompt_template, vector_store):
                chain = RetrievalQA.from_chain_type(
                llm=llm,chain_type="stuff",
                retriever=vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5}),
                return_source_documents=True,
                chain_type_kwargs={"prompt": prompt_template})
                return chain
            qa_chain = create_retrieval_chain(
                llm = llm,
                prompt_template=create_prompt_template(CUSTOM_PROMPT_TEMPLATE), 
                vector_store=db)
            response = qa_chain.invoke({"query": prompt})
            result=response["result"]
            #source_documents=response["source_documents"]
            
            st.chat_message('assistant').markdown(result)
            st.session_state.messages.append({'role':'assistant', 'content': result})
        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()