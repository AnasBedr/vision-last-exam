FROM python:3.11-slim
RUN pip install --no-cache-dir numpy scipy pillow matplotlib opencv-python-headless
WORKDIR /workspace
COPY assets/ /workspace/
CMD ["sleep", "infinity"]
