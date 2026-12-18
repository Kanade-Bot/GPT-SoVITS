from GPT_SoVITS.Accel.PyTorch.AR.t2s_model_abc import (
    SinePositionalEmbedding,
    TokenEmbedding,
)

SinePositionalEmbeddingNested = SinePositionalEmbedding

# Accel 会按模块名整体替换 AR.models.embedding，这里显式再导出
__all__ = ["SinePositionalEmbedding", "SinePositionalEmbeddingNested", "TokenEmbedding"]
