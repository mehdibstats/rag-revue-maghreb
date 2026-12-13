FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements_rag.txt .
RUN pip install --no-cache-dir -r requirements_rag.txt
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"
COPY . .
CMD streamlit run app.py --server.port=8080 --server.address=0.0.0.0 --server.headless=true