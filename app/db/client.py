from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from app.core.config import settings # Asumiendo que tienes un config.py

engine = create_engine(settings.database_url)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Dependencia para FastAPI (Yield)
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()