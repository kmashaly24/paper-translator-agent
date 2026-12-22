from enum import Enum


class JobStatusEnum(str, Enum):
    CREATED = "created"
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_PREREQUISITES = "awaiting_prerequisites"
    AWAITING_STYLE = "awaiting_style"
    COMPLETED = "completed"
    FAILED = "failed"
