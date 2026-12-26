FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml ./
COPY dashboard/ ./dashboard/
COPY src/ ./src/
COPY datasets/ ./datasets/
COPY reports/scored_applications.csv reports/scored_customers.csv ./reports/

EXPOSE 8501

CMD ["streamlit", "run", "dashboard/app.py"]
