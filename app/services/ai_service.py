# Compatibilidad con LangChain 1.x
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOllama
from langchain_community.vectorstores import PGVector
from langchain_community.embeddings import OllamaEmbeddings
from app.core.config import settings

class AIService:
    def __init__(self):
        # Inicializamos los embeddings (Modelos de vectores)
        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url=settings.ollama_base_url
        )
        
        # El cerebro: Llama 3
        self.llm = ChatOllama(
            model="llama3",
            base_url=settings.ollama_base_url
        )
        
        # Conexión a pgvector en Postgres
        self.vector_store = PGVector(
            connection_string=settings.database_url,
            embedding_function=self.embeddings,
            collection_name="internal_docs"
        )

    def ask(self, query: str):
        # 1. Definimos el System Prompt (Instrucciones para la IA)
        system_prompt = (
            "You are a helpful assistant for internal documentation. "
            "Use the provided context to answer the question. "
            "If the answer is not in the context, say that you don't know. "
            "Keep your answer short and professional."
            "\n\n"
            "{context}"
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", "{input}"),
            ]
        )

        # 2. Creamos la cadena de procesamiento de documentos
        combine_docs_chain = create_stuff_documents_chain(self.llm, prompt)

        # 3. Configuramos el recuperador (trae los 3 mejores resultados)
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})

        # 4. Creamos la cadena final de RAG
        retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

        # 5. Ejecutamos la consulta y retornamos el resultado
        return retrieval_chain.invoke({"input": query})