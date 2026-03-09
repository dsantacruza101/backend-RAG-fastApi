from fastapi import FastAPI, HTTPException
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.ai_service import AIService
from app.services.ingest_service import IngestService # Asumiendo que creaste este

app = FastAPI(title="Internal Documentation AI Assistant")

# Inicializamos los servicios
ai_service = AIService()
ingest_service = IngestService()

@app.get("/")
async def root():
    return {"status": "AI Server is running"}

@app.post("/ingest")
async def ingest_data(content: str, source: str = "manual"):
    """
    Endpoint para guardar información en la base de datos vectorial.
    """
    try:
        # Aquí puedes pasar un path de archivo o el texto directo
        # Por ahora lo haremos simple con texto directo para probar
        result = ingest_service.process_text(content, source)
        return {"message": "Data ingested successfully", "details": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Endpoint para chatear con Llama 3 usando RAG.
    """
    try:
        response = ai_service.ask(request.message)
        # La respuesta de LangChain viene en un diccionario con la llave 'answer'
        return ChatResponse(answer=response["answer"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))