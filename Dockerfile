# Stage 1: build the React app
FROM node:20-slim AS frontend
WORKDIR /app
COPY frontend-web/package.json frontend-web/package-lock.json ./
RUN npm ci
COPY frontend-web/ ./
RUN npm run build

# Stage 2: FastAPI serves the API and the built site
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY backend-api/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend-api/ ./
COPY --from=frontend /app/dist ./static
# Railway provides PORT; 8000 is the local fallback
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
