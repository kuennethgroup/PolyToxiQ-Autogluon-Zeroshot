# app/Dockerfile
# FROM python:3.10-slim
# WORKDIR /app
# RUN apt-get update && apt-get install -y \
#     build-essential \
#     curl \
#     software-properties-common \
#     git \
# && rm -rf /var/lib/apt/lists/*
# COPY ./ ./
# RUN pip3 install -r requirements.txt
# EXPOSE 8501
# HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health
# ENTRYPOINT ["streamlit", "run", "PolytoxiQ.py", "--server.port=8501", "--server.address=0.0.0.0"]

# app/Dockerfile
FROM python:3.10-bookworm
WORKDIR /app
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    software-properties-common \
    git \
    libcairo2 \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    libgirepository-1.0-1 \
    libfreetype6 \
    fonts-dejavu-core \
&& rm -rf /var/lib/apt/lists/*
COPY ./ ./
RUN pip3 install -r requirements.txt 
EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health
ENTRYPOINT ["streamlit", "run", "PolytoxiQ.py", "--server.port=8501", "--server.address=0.0.0.0"]
