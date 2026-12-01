"""Consistent model/version synchronization for distributed workers."""


class ModelSynchronizer:
    """Load the initial model and each newly published atomic snapshot once."""

    def __init__(self, store, model):
        self.store = store
        self.model = model
        self.version = None
        self.loaded = False

    def sync(self) -> bool:
        """Synchronize if needed and return whether a usable model is loaded."""
        published_version = self.store.version()
        if published_version is None:
            return self.loaded
        if self.loaded and published_version == self.version:
            return True

        loaded_version = self.store.load_latest(self.model)
        if loaded_version is None:
            return self.loaded
        self.version = int(loaded_version)
        self.loaded = True
        return True
