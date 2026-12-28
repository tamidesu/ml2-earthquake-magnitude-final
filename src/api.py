import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from service import EXAMPLES, MagnitudeService, UnusableSignal

PAGE = Path(__file__).with_name('demo_page.html')
LONGEST_SIGNAL = 60_000


class Signal(BaseModel):
    model_config = ConfigDict(extra='forbid')

    counts: Annotated[list[FiniteFloat], Field(max_length=LONGEST_SIGNAL, description='Vertical channel, raw counts')]
    sample_rate: Annotated[Literal[100], Field(description='Samples per second; other rates are not supported')]
    p_index: Annotated[int, Field(ge=0, description='Position of the P arrival in counts')]
    sensitivity: Annotated[FiniteFloat, Field(gt=0, description='Counts per m/s')]
    magnitude_type: Literal['ml', 'mb']
    qz_correction: Annotated[bool, Field(description='Offset and interval learned from QZ records before 2025')] = False


class Estimate(BaseModel):
    seconds: int
    magnitude: float
    low: float
    high: float


class Answer(BaseModel):
    estimates: list[Estimate]
    interval: str = '90%'
    warnings: list[str]


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(1)
    app.state.service = MagnitudeService()
    app.state.examples = json.loads(EXAMPLES.read_text(encoding='utf-8'))
    yield


app = FastAPI(title='Magnitude from the first 3 seconds', version='1.0.0', lifespan=lifespan)


@app.get('/', include_in_schema=False)
def page():
    return FileResponse(PAGE, media_type='text/html')


@app.get('/qr.png', include_in_schema=False)
def demo_qr():
    return FileResponse(EXAMPLES.with_name('qr.png'), media_type='image/png')


@app.get('/health')
def health(request: Request):
    return {'status': 'ok', 'windows_s': list(request.app.state.service.models)}


@app.get('/examples')
def examples(request: Request):
    return request.app.state.examples


@app.post('/predict')
def predict(signal: Signal, request: Request) -> Answer:
    try:
        estimates, warnings = request.app.state.service.estimate(
            signal.counts, signal.p_index, signal.sensitivity, signal.magnitude_type, signal.qz_correction)
    except UnusableSignal as problem:
        raise HTTPException(422, str(problem)) from problem
    return Answer(estimates=estimates, warnings=warnings)
