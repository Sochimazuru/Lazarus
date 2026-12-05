FROM python:3.12-slim

# MinerU is large; by default PDFs are parsed on a temporary RunPod GPU (`lazarus index --gpu`)
# or any mineru-api server set in LAZARUS_MINERU_API_URL. Build with WITH_MINERU=true to
# parse locally inside the container instead.
ARG WITH_MINERU=false

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface LAZARUS_DATA_DIR=/data

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY lazarus ./lazarus
RUN pip install --no-cache-dir ".[embed]" \
    && if [ "$WITH_MINERU" = "true" ]; then pip install --no-cache-dir ".[parse]"; fi

RUN useradd --create-home lazarus && mkdir -p /data /cache && chown lazarus /data /cache
USER lazarus
EXPOSE 8000
CMD ["uvicorn", "lazarus.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
