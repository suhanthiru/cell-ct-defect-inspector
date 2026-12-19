FROM python:3.12-slim
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
COPY pyproject.toml ./
COPY cell_ct ./cell_ct
RUN pip install .
COPY evidence/study/model.pt evidence/study/calibration.json ./evidence/study/
COPY evidence/projection-study/model.pt evidence/projection-study/calibration.json ./evidence/projection-study/
USER 65534:65534
EXPOSE 8765
ENTRYPOINT ["python", "-m", "cell_ct", "serve", "--host", "0.0.0.0"]
CMD ["--run", "evidence/projection-study"]
