FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md requirements-dashboard.txt ./
COPY src ./src
COPY streamlit_app.py ./
COPY phase2_results ./phase2_results
COPY toy_tampering_results ./toy_tampering_results
COPY real_model_experiments/qwen25_05b_cpu/scan.json ./real_model_experiments/qwen25_05b_cpu/scan.json
COPY real_model_experiments/qwen25_05b_cpu/analysis ./real_model_experiments/qwen25_05b_cpu/analysis
RUN pip install --no-cache-dir . -r requirements-dashboard.txt \
    && useradd --create-home --uid 10001 demo \
    && chown -R demo:demo /app
USER demo
EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
