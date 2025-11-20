#python image
FROM python:3.9-slim

# work directory to start with
WORKDIR /app

# system dependencies and basic system tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# requirements
COPY conda_environment.yml /app/conda_environment.yml

# pip requirements
RUN pip install --upgrade pip
RUN pip install fastapi uvicorn pandas==2.1.1 scikit-learn==1.3.1 requests

# copy files
COPY app/ /app/app/
COPY model/ /app/model/
COPY scripts/ /app/scripts/
COPY data/ /app/data/

# expose API port
EXPOSE 8000

# start the API server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
