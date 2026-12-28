import os

from eduval.judge import Judge


# адаптер OpenRouter: судья на заданной модели через OpenAI-совместимый API (ключ в env OPENROUTER_API_KEY)
def openrouter_judge(model: str = "google/gemini-2.5-flash", temperature: float = 0.0) -> Judge:
    from openai import OpenAI  # ленивый импорт: сетевая зависимость опциональна

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ.get("OPENROUTER_API_KEY"))

    def judge(prompt: str, schema: dict | None = None) -> str:
        if schema is None:
            fmt = {"type": "json_object"}
            extra = {}
        else:
            spec = {"name": "verdict", "strict": True, "schema": schema}
            fmt = {"type": "json_schema", "json_schema": spec}
            extra = {"provider": {"require_parameters": True}}
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            response_format=fmt,
            extra_body=extra,
        )
        return completion.choices[0].message.content or ""

    return judge
