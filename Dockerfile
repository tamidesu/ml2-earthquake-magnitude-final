FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src src
COPY demo demo
COPY results/models/cnn_1s_seed0.pt results/models/cnn_2s_seed0.pt results/models/cnn_3s_seed0.pt results/models/
RUN useradd --create-home demo
USER demo
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=20s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
