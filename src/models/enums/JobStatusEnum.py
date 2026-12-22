from enum import StrEnum


class JobStatusEnum(StrEnum):
    CREATED = "created"
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_PREREQUISITES = "awaiting_prerequisites"
    AWAITING_STYLE = "awaiting_style"
    COMPLETED = "completed"
    FAILED = "failed"
