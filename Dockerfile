# OpenWAAM web server. Build: docker build -t openwaam .   Run: docker run -p 8000:8000 -v openwaam_jobs:/data openwaam
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY openwaam ./openwaam
RUN pip install --no-cache-dir ".[server]"
RUN useradd --create-home waam && mkdir /data && chown waam /data
USER waam
ENV MPLBACKEND=Agg
EXPOSE 8000
CMD ["openwaam", "serve", "--host", "0.0.0.0", "--port", "8000", "--jobs", "/data"]
