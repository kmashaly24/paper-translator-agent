from enum import Enum


class ResponseEnum(str, Enum):
    JOB_NOT_FOUND = "Job not found"
    JOB_NOT_READY = "Translated PDF is not ready"
    INVALID_UPLOAD = "Only application/pdf uploads are supported"
