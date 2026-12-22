from helpers.config import Settings
from stores.storage.providers.S3StorageProvider import StorageClient


class StorageProviderFactory:
    @staticmethod
    def create(settings: Settings) -> StorageClient:
        return StorageClient(settings)
