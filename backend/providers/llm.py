
import time
import logging
import httpx

from backend.config import settings

logger = logging.getLogger(__name__)


class ServiceUnavailable(Exception):
    pass


class ProviderCapacityExceeded(ServiceUnavailable):
    pass


class LLMProvider:
    def __init__(self):
        self.cooldowns = {}

    async def complete(self, messages: list[dict]) -> str:
        if not settings.LLM_API_KEY:
            logger.error("LLM API key is not configured")
            raise ServiceUnavailable()

        models = list(dict.fromkeys(
            model for model in [
                settings.LLM_MODEL,
                settings.FALLBACK_MODEL,
            ]
            if model
        ))

        headers = {
            "Authorization": (
                f"Bearer {settings.LLM_API_KEY}"
            ),
            "Content-Type": "application/json",
        }

        capacity_reached = False

        async with httpx.AsyncClient(
            timeout=settings.REQUEST_TIMEOUT
        ) as client:

            for model in models:
                cooldown = self.cooldowns.get(model, 0)

                if time.monotonic() < cooldown:
                    capacity_reached = True
                    continue

                payload = {
                    "model": model,
                    "messages": messages,
                    "stream": False,
                }

                if "gpt-oss" in model.lower():
                    payload["reasoning_effort"] = "low"
                    payload["max_completion_tokens"] = (
                        settings.MAX_COMPLETION_TOKENS
                    )
                else:
                    payload["max_tokens"] = (
                        settings.MAX_COMPLETION_TOKENS
                    )
                    payload["temperature"] = 0.5

                try:
                    response = await client.post(
                        f"{settings.LLM_BASE_URL}/chat/completions",
                        headers=headers,
                        json=payload,
                    )

                    if response.status_code == 429:
                        try:
                            retry_after = float(
                                response.headers.get(
                                    "retry-after", "30"
                                )
                            )
                        except ValueError:
                            retry_after = 30

                        self.cooldowns[model] = (
                            time.monotonic()
                            + max(1, retry_after)
                        )

                        capacity_reached = True

                        logger.warning(
                            "Model capacity reached: %s",
                            model,
                        )

                        continue

                    if response.status_code != 200:
                        logger.warning(
                            "Provider returned HTTP %s",
                            response.status_code,
                        )
                        continue

                    data = response.json()

                    answer = (
                        data["choices"][0]["message"]
                        .get("content") or ""
                    ).strip()

                    if answer:
                        return answer

                except httpx.RequestError:
                    logger.warning(
                        "Provider connection failed"
                    )

                except (
                    ValueError,
                    KeyError,
                    IndexError,
                    TypeError,
                    AttributeError,
                ):
                    logger.warning(
                        "Invalid provider response"
                    )

        if capacity_reached:
            raise ProviderCapacityExceeded()

        raise ServiceUnavailable()


llm = LLMProvider()
