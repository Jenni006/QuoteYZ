from fastapi import FastAPI

app = FastAPI(
    title="QuoteYZ API",
    description="Intelligent Quote Decision Engine",
    version="0.1.0",
)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "QuoteYZ API",
        "version": "0.1.0",
    }