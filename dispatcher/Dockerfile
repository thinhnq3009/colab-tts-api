FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080
WORKDIR /app
COPY dispatcher/requirements.txt dispatcher/requirements.txt
RUN pip install --no-cache-dir -r dispatcher/requirements.txt \
    && groupadd --system dispatcher \
    && useradd --system --gid dispatcher --no-create-home dispatcher
COPY dispatcher/ dispatcher/
COPY shared/ shared/
COPY universal/ universal/
USER dispatcher
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn dispatcher.app:create_app --factory --host 0.0.0.0 --port \"$PORT\" --no-access-log"]
