# Adapted from https://github.com/jik876/hifi-gan under the MIT license.
# LICENSE is in the incl_licenses directory.
from typing import Any


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self

    def __getattr__(self, key: str) -> Any:
        # keys are exposed as attributes through self.__dict__ = self; anything else keeps raising AttributeError
        raise AttributeError(f"'{type(self).__name__}' object has no attribute {key!r}")
