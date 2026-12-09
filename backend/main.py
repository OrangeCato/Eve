
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.api.chat import router as chat_router
from backend.api.system import router as system_router


app = FastAPI(
    title="E.V.E. API",
    description=(
        "Backend for the E.V.E. interactive assistant."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

app.include_router(chat_router)
app.include_router(system_router)


@app.get("/")
async def root():
    return {
        "name": "E.V.E.",
        "status": "online",
    }
