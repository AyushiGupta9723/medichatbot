import os
from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


#step 1: load the LLM

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation",
    temperature=0.5,
    max_new_tokens=512
)
llm=ChatHuggingFace(llm=llm)

#step 2: create a prompt template
def create_prompt_template():
    prompt = PromptTemplate(
        template="Answer the question based on the context: {context}\nQuestion: {question}",
        input_variables=["context", "question"]
    )
    return prompt

embedding_model= HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db=FAISS.load_local("vector_store/faiss_index", embedding_model,allow_dangerous_deserialization=True)


#step 3: create a retrieval chain
def create_retrieval_chain(llm, prompt_template, vector_store):
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt_template}
    )
    return chain

qa_chain = create_retrieval_chain(
    llm = llm,
    prompt_template=create_prompt_template(), 
    vector_store=db)


# The vector store is now ready to be used for question answering.

user_query = input("Enter your question: ")
result = qa_chain.invoke({"query": user_query})
print("Answer:", result['result'])



