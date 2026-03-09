from sqlalchemy import Column, Integer, String, Text
from pgvector.sqlalchemy import Vector
from app.db.client import Base

class DocumentMetadata(Base):
    __tablename__ = "embeddings_store"

    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text, nullable=False)  # El texto del chunk
    source = Column(String)                # Nombre del archivo (ej: "manual.pdf")
    embedding = Column(Vector(1536))       # El vector matemático