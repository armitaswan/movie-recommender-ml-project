FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PORT=8000
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src src
COPY app app
COPY docs/results docs/results
RUN python -m src.train --demo --bootstrap 300
RUN useradd --create-home cine && chown -R cine:cine /app
USER cine
EXPOSE 8000
CMD ["python", "-m", "app.app"]
