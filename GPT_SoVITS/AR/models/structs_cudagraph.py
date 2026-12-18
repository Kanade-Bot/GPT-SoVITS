from GPT_SoVITS.Accel.PyTorch.AR.structs import T2SRequest, T2SResult, T2SSession

# Accel 会按模块名整体替换 AR.models.structs，这里显式再导出
__all__ = ["T2SRequest", "T2SResult", "T2SSession"]
