FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 RETAIN_MODEL=/model
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "--factory", "retain.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
