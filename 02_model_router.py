import os
import time
from dataclasses import dataclass
from dotenv import load_dotenv
from openai import APIError, APITimeoutError, NotFoundError, OpenAI, RateLimitError

load_dotenv()


@dataclass
class RouterResponse:
    content: str
    model_used: str
    finish_reason: str | None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    fallback_used: bool = False


class ModelRouter:
    def __init__(
        self,
        primary_model: str = "openai/gpt-oss-20b",
        fallback_model: str = "openai/gpt-oss-120b",
        api_key: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
    ) -> None:
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError("Falta GROQ_API_KEY en el entorno o en el archivo .env")

        self.client = OpenAI(api_key=resolved_key, base_url=base_url)
        self.primary_model = primary_model
        self.fallback_model = fallback_model

    def _invoke(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        latency_offset_ms: float = 0.0,
    ) -> RouterResponse:
        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        elapsed_ms = latency_offset_ms + (time.perf_counter() - start) * 1000

        choice = response.choices[0]
        usage = response.usage
        text = (choice.message.content or "").strip()

        return RouterResponse(
            content=text,
            model_used=model,
            finish_reason=choice.finish_reason,
            latency_ms=round(elapsed_ms, 1),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 500,
    ) -> RouterResponse:
        start_total = time.perf_counter()
        try:
            result = self._invoke(
                model=self.primary_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if result.finish_reason == "length" and not result.content:
                spent_ms = (time.perf_counter() - start_total) * 1000
                fallback_res = self._invoke(
                    model=self.fallback_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    latency_offset_ms=spent_ms,
                )
                fallback_res.fallback_used = True
                return fallback_res

            return result

        except (APIError, APITimeoutError, RateLimitError, NotFoundError):
            spent_ms = (time.perf_counter() - start_total) * 1000
            fallback_res = self._invoke(
                model=self.fallback_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                latency_offset_ms=spent_ms,
            )
            fallback_res.fallback_used = True
            return fallback_res


# if __name__ == "__main__":
#     router = ModelRouter()
#     sample_messages = [
#         {"role": "system", "content": "Responde en español de forma clara y concisa."},
#         {"role": "user", "content": "Explica en 2 frases qué es un fallback en sistemas distribuidos."},
#     ]

#     res = router.complete(sample_messages, temperature=0.2, max_tokens=500)
#     print(f"Modelo usado: {res.model_used} | Fallback: {res.fallback_used} | {res.latency_ms} ms")
#     print(f"Finish reason: {res.finish_reason} | Tokens: {res.prompt_tokens} in / {res.completion_tokens} out")
#     print(f"Respuesta:\n{res.content}")

def trim_history(
    history: list[dict[str, str]],
    max_non_system_messages: int = 6,
) -> list[dict[str, str]]:
    """Conserva el mensaje system inicial y los últimos N mensajes de diálogo."""
    system_msgs = [m for m in history if m["role"] == "system"]
    dialog_msgs = [m for m in history if m["role"] != "system"]
    return system_msgs + dialog_msgs[-max_non_system_messages:]


def run_cli_chat(
    router: ModelRouter,
    system_prompt: str = "Eres un asistente técnico conciso y claro en español.",
    max_history_messages: int = 6,
    temperature: float = 0.3,
    max_tokens: int = 500,
) -> None:
    history: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    session_tokens = 0
    fallback_count = 0

    print("\n--- Chat con ModelRouter (escribe 'salir' para terminar, '/fallback' para forzar prueba) ---")
    while True:
        user_input = input("\nTú: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"salir", "exit", "quit"}:
            print(f"\nSesión cerrada. Tokens totales: {session_tokens} | Fallbacks: {fallback_count}")
            break
        force_fallback = False
        original_primary = router.primary_model
        if user_input == "/fallback":
            router.primary_model = "modelo-inexistente-para-prueba"
            force_fallback = True
            prompt_to_send = "Responde en una frase qué es un sistema de respaldo."
        else:
            prompt_to_send = user_input

        history.append({"role": "user", "content": prompt_to_send})
        trimmed = trim_history(history, max_non_system_messages=max_history_messages)

        try:
            res = router.complete(
                messages=trimmed,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        finally:
            if force_fallback:
                router.primary_model = original_primary

        history.append({"role": "assistant", "content": res.content})
        session_tokens += res.total_tokens
        if res.fallback_used:
            fallback_count += 1

        print(f"\nAsistente ({res.model_used}): {res.content}")
        print(
            f"[telemetría] fallback={res.fallback_used} | finish={res.finish_reason} | "
            f"latencia={res.latency_ms} ms | tokens={res.prompt_tokens} in / {res.completion_tokens} out "
            f"(acumulado sesión: {session_tokens})"
        )


if __name__ == "__main__":
    router = ModelRouter()
    run_cli_chat(router)