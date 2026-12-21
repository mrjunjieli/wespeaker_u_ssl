def __getattr__(name):
    if name in ("load_model", "load_model_pt"):
        from wespeaker.cli import speaker
        return getattr(speaker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["load_model", "load_model_pt"]
