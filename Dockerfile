FROM python:3.10-slim

WORKDIR /app

# System deps for psycopg, lxml, etc.
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc libpq-dev && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all application modules and data
COPY config.py agents.py tickers.py evaluator.py bot.py run.py ./
COPY tickers.csv .

CMD ["python", "run.py"]
