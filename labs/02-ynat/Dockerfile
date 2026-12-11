FROM pytorch/pytorch:2.10.0-cuda12.6-cudnn9-runtime@sha256:4ec910830ec6c3b837d5621b6f995a31638d3b0824bf0ed4fcaeba7dd4f89b48
WORKDIR /work
COPY labs/02-ynat/requirements-train.lock ./
RUN pip install --break-system-packages --no-cache-dir -r requirements-train.lock
RUN pip freeze > /opt/requirements-resolved.txt
COPY labs/02-ynat/run.sh labs/02-ynat/storage.py labs/02-ynat/settings.py labs/02-ynat/preflight.py labs/02-ynat/train.py labs/02-ynat/checkpointing.py ./
RUN mkdir -p /lesson && cp *.py /lesson/
RUN printf 'from train import make_model, train_classifier, MODEL_CONFIGS\n' > /lesson/fashion_classifier.py \
    && printf 'from checkpointing import main\nif __name__ == "__main__":\n    main()\n' > /lesson/checkpoint_resume_case.py
ENV PYTHONUNBUFFERED=1

COPY container/bootstrap.py container/catalog.json /opt/sat/
ENV SAT_LAB_PROFILE=ynat
ENTRYPOINT ["python", "/opt/sat/bootstrap.py"]
CMD ["python", "/work/train.py"]
