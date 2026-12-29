FROM python:3.12-slim
RUN pip install --no-cache-dir numpy scipy pillow matplotlib scikit-learn opencv-python-headless
WORKDIR /workspace
COPY assets/ /workspace/
CMD ["sleep", "infinity"]
