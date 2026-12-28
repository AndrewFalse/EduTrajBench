from eduval.semantic import Embedder


# адаптер fastembed: лёгкий мультиязычный эмбеддер на onnxruntime без torch.
# опциональная зависимость: требует отдельно установленного пакета `fastembed` (не входит в основные зависимости)
def fastembed_embedder(model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") -> Embedder:
    from fastembed import TextEmbedding  # ленивый импорт: модельная зависимость опциональна

    model = TextEmbedding(model_name)
    return lambda text: next(iter(model.embed([text]))).tolist()
