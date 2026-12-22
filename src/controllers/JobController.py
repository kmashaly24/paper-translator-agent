from controllers.BaseController import BaseController
from helpers.runtime import Runtime


class JobController(BaseController):
    """HTTP-facing job orchestration. Route handlers keep the existing workflow."""

    def __init__(self, runtime: Runtime) -> None:
        super().__init__(runtime.settings)
        self.runtime = runtime

    def get_job(self, job_id: str):
        return self.runtime.job_store.get(job_id)
