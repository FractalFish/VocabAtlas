from .base import ProjectionProvider
from .pca import PCAProjection
from .umap import UMAPProjection


class ProjectionRegistry:
    """Registry for dimensionality reduction backends."""

    _providers: dict[str, type[ProjectionProvider]] = {
        "umap": UMAPProjection,
        "pca": PCAProjection,
    }

    @classmethod
    def create(cls, method: str, **kwargs) -> ProjectionProvider:
        key = method.lower()
        if key not in cls._providers:
            available = ", ".join(cls._providers)
            raise ValueError(f"Unknown projection method: '{method}'. Available: {available}")
        return cls._providers[key](**kwargs)

    @classmethod
    def list_projections(cls) -> list[str]:
        return list(cls._providers)

    @classmethod
    def list_projections_meta(cls) -> list[dict]:
        """Return projection methods with parameter schemas."""
        result = []
        for key, provider_cls in cls._providers.items():
            schema = getattr(provider_cls, "PARAMETER_SCHEMA", [])
            result.append({
                "key": key,
                "label": getattr(provider_cls, "PROJECTION_LABEL", key.title()),
                "parameters": schema,
            })
        return result


__all__ = ["ProjectionRegistry"]
