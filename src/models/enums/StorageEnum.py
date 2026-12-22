from enum import StrEnum


class StorageEnum(StrEnum):
    SOURCE_PDF = "source_pdf"
    SOURCE_MD = "source_md"
    TRANSLATED_MD = "translated_md"
    OUTPUT_PDF = "output_pdf"
    FIGURE = "figure"
    TABLE = "table"
    MATH = "math"
