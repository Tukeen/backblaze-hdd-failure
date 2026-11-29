FROM python:3.12-slim-bookworm

# Spark 4.x wymaga Javy 17+; procps jest potrzebny skryptom startowym Sparka
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
CMD ["python", "run_pipeline.py"]
