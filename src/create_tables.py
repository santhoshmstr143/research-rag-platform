from src.database import Base
from src.database import engine

import src.db_models

Base.metadata.create_all(bind=engine)

print("Tables created successfully!")