FROM python:3.12-slim

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Bake the GPT-2 BPE files into the image, so that a start doesn't download them
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache
RUN python -c "import tiktoken; tiktoken.get_encoding('gpt2')"

COPY . .

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port $PORT"]
