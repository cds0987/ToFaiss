import inspect
import keyword

from .exceptions import FaissConfigError

CLASS_REGISTRY: dict = {}


def filter_kwargs(cls, metadata: dict) -> dict:
    """
    Return a sub-dict of *metadata* that is safe to pass to cls.__init__.

    If the constructor declares **kwargs every valid identifier key is kept.
    Otherwise only explicitly declared parameter names are kept.
    """
    sig = inspect.signature(cls.__init__)
    params = sig.parameters

    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    if has_var_keyword:
        return {
            k: v
            for k, v in metadata.items()
            if isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k)
        }

    return {k: v for k, v in metadata.items() if k in params}


def from_metadata(metadata: dict):
    cls_name = metadata.get("class")
    if not cls_name:
        raise FaissConfigError(
            "Metadata is missing required key 'class'. "
            f"Available classes: {sorted(CLASS_REGISTRY)}"
        )
    if cls_name not in CLASS_REGISTRY:
        raise FaissConfigError(
            f"Unknown class '{cls_name}'. "
            f"Registered classes: {sorted(CLASS_REGISTRY)}"
        )
    cls = CLASS_REGISTRY[cls_name]
    kwargs = filter_kwargs(cls, metadata)
    return cls(**kwargs)
