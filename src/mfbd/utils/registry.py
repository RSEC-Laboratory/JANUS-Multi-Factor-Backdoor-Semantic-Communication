from typing import Callable, Dict


class Registry:
    """A minimal name -> builder registry so architectures / heads can be selected
    from config strings (``arch.name: swinjscc``)."""

    def __init__(self, name: str):
        self.name = name
        self._builders: Dict[str, Callable] = {}

    def register(self, key: str):
        def deco(fn: Callable):
            if key in self._builders:
                raise KeyError(f"{key!r} already registered in {self.name}")
            self._builders[key] = fn
            return fn

        return deco

    def build(self, key: str, *args, **kwargs):
        if key not in self._builders:
            raise KeyError(
                f"{key!r} not found in registry {self.name}. "
                f"Available: {sorted(self._builders)}"
            )
        return self._builders[key](*args, **kwargs)

    def keys(self):
        return sorted(self._builders)


ARCHES = Registry("arches")
HEADS = Registry("heads")
