"""
autotab.api.main
================
FastAPI application entry point.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from autotab.api.errors import AutoTabError, autotab_error_handler
from autotab.api.routes import router

app = FastAPI(
    title="AutoTab API",
    description="Meta-Learning for Automatic Model Recommendation on Tabular Datasets",
    version="1.0.0",
)

# CORS configuration for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register exception handlers
app.add_exception_handler(AutoTabError, autotab_error_handler)

# Include routes
app.include_router(router, prefix="/api/v1")


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
