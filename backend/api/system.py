
from fastapi import APIRouter

router = APIRouter(
    prefix="/api",
    tags=["System"],
)


@router.get("/health")
async def health():
    return {
        "ok": True,
        "service": "E.V.E.",
    }


@router.get("/info")
async def info():
    return {
        "name": "E.V.E.",
        "description": (
            "Interactive vision, gesture "
            "and voice assistant"
        ),
        "capabilities": {
            "conversation": "backend",
            "hand_tracking": "browser",
            "gesture_control": "browser",
            "object_detection": "browser",
            "speech_recognition": "browser",
            "speech_synthesis": "browser",
            "weather": "external_api",
        },
    }
