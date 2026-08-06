"""
autotab.api.errors
==================
Exception handlers for the API.
"""

from fastapi import Request
from fastapi.responses import JSONResponse

class AutoTabError(Exception):
    pass


class DatasetProcessingError(AutoTabError):
    pass


class RecommendationError(AutoTabError):
    pass


async def autotab_error_handler(request: Request, exc: AutoTabError) -> JSONResponse:
    status_code = 400
    if isinstance(exc, DatasetProcessingError):
        status_code = 422
    elif isinstance(exc, RecommendationError):
        status_code = 500
        
    return JSONResponse(
        status_code=status_code,
        content={"detail": str(exc)},
    )
