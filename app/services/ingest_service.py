from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import PGVector
from app.core.config import settings

class IngestService:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url=settings.ollama_base_url,
        )

    def _store_documents(self, documents):
        PGVector.from_documents(
            embedding=self.embeddings,
            documents=documents,
            connection_string=settings.database_url,
            collection_name="internal_docs",
        )

    def process_file(self, file_path: str):
        # 1. CARGAR (LangChain Loader)
        loader = TextLoader(file_path)
        raw_documents = loader.load()

        # 2. DIVIDIR (LangChain Splitter)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        documents = text_splitter.split_documents(raw_documents)

        # 3. EMBED Y GUARDAR (LangChain VectorStore)
        # Esto automáticamente convierte el texto a vectores y los guarda en pgvector
        self._store_documents(documents)
        return {"status": "success", "chunks": len(documents)}

    def process_text(self, content: str, source: str = "manual"):
        raw_documents = [Document(page_content=content, metadata={"source": source})]
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        documents = text_splitter.split_documents(raw_documents)
        self._store_documents(documents)
        return {"status": "success", "chunks": len(documents), "source": source}