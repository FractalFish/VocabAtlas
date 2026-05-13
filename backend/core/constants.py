"""
Central constants and defaults for the Latent Lens backend.

All tunable default values live here so they have a single source of truth.
Services and routes import from this module instead of hardcoding magic numbers.
"""

# ---------------------------------------------------------------------------
# Model / Provider defaults
# ---------------------------------------------------------------------------

DEFAULT_PROVIDER_NAME: str = "huggingface"
DEFAULT_MODEL_PATH: str = ""

# ---------------------------------------------------------------------------
# UMAP defaults
# ---------------------------------------------------------------------------

DEFAULT_UMAP_N_COMPONENTS: int = 3
DEFAULT_UMAP_N_NEIGHBORS: int = 15
DEFAULT_UMAP_MIN_DIST: float = 0.1
DEFAULT_UMAP_METRIC: str = "euclidean"
DEFAULT_UMAP_RANDOM_STATE: int = 55
DEFAULT_DIM_REDUCTION_RANDOM_STATE: int = 123

# ---------------------------------------------------------------------------
# HDBSCAN defaults
# ---------------------------------------------------------------------------

DEFAULT_MIN_CLUSTER_SIZE: int = 5
DEFAULT_MIN_SAMPLES: int = 5
DEFAULT_CLUSTER_METRIC: str = "euclidean"

# Vocabulary clustering endpoint uses larger defaults because the full
# vocabulary has many more points than a typical embedding batch.
DEFAULT_VOCAB_MIN_CLUSTER_SIZE: int = 30
DEFAULT_VOCAB_MIN_SAMPLES: int = 5

# ---------------------------------------------------------------------------
# LOD (Level of Detail) defaults
# ---------------------------------------------------------------------------

DEFAULT_LOD_THRESHOLDS: list[float] = [0, 10, 25, 50]
DEFAULT_LOD_MAX_POINTS: int = 50_000

DEFAULT_LOD_LEVELS: list[dict] = [
    {"distance": 0, "point_size": 0.08, "segments": 16, "use_instancing": True},
    {"distance": 10, "point_size": 0.1, "segments": None, "use_instancing": False},
    {"distance": 25, "point_size": 0.05, "segments": None, "use_instancing": False},
    {"distance": 50, "point_size": 0.02, "segments": None, "use_instancing": False},
]

# ---------------------------------------------------------------------------
# Generation defaults
# ---------------------------------------------------------------------------

DEFAULT_GENERATION_MAX_TOKENS: int = 50
DEFAULT_GENERATION_TEMPERATURE: float = 0.7
DEFAULT_GENERATION_TOP_K: int = 10
DEFAULT_GENERATION_TOP_P: float = 0.9

# ---------------------------------------------------------------------------
# Cache / Persistence
# ---------------------------------------------------------------------------

CACHE_APP_NAME: str = "latent_lens"
