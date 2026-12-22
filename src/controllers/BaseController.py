from helpers.config import Settings, get_settings


class BaseController:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
