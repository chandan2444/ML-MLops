FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run the full pipeline on container start, then launch the Streamlit app
CMD ["sh", "-c", "python pipeline.py --stage all && streamlit run app.py --server.port=8501 --server.address=0.0.0.0"]

EXPOSE 8501
