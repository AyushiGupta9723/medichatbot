from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

#STEP 1 : LOAD THE RAW PDF(s)
data_path= "data/"
def load_documents_from_directory(data):
    loader = DirectoryLoader(data, glob="*.pdf", loader_cls=PyPDFLoader)
    documents=loader.load()
    return documents

load_documents_from_directory=load_documents_from_directory(data=data_path)
#print(len(load_documents_from_directory))

#STEP 2 : SPLIT THE RAW PDF(s) INTO CHUNKS
def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = text_splitter.split_documents(documents)
    return split_docs

split_documents=split_documents(documents=load_documents_from_directory)
#print(len(split_documents))


#STEP 3 : create vector embeddings

def create_vector_embeddings(documents):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embeddings

embeddings= create_vector_embeddings(documents=split_documents)


#STEP 4 : Save the vector store to faiss index file
def save_vector_store(documents, embeddings):
    vector_store = FAISS.from_documents(documents, embeddings)
    vector_store.save_local("vector_store/faiss_index")
    return vector_store

vector_store = save_vector_store(documents=split_documents, embeddings=embeddings)