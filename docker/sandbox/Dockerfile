FROM python:3.13.7-slim-bookworm@sha256:adafcc17694d715c905b4c7bebd96907a1fd5cf183395f0ebc4d3428bd22d92d

RUN apt-get update \
    && apt-get install -y --no-install-recommends fontconfig fonts-wqy-zenhei \
    && rm -rf /var/lib/apt/lists/*

COPY docker/sandbox/requirements.txt /opt/sandbox-requirements.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: -r /opt/sandbox-requirements.txt

ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd --gid 10001 sandbox \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin sandbox \
    && mkdir /opt/mpl-cache \
    && MPLCONFIGDIR=/opt/mpl-cache HOME=/tmp python -c 'from matplotlib import font_manager; font_manager.findfont("WenQuanYi Zen Hei", fallback_to_default=False)' \
    && chmod -R a+rX /opt/mpl-cache

COPY docker/sandbox/entrypoint.py /app/entrypoint.py
COPY src/agent_app/runtime_core/ /app/runtime_core/

USER 10001:10001
ENTRYPOINT ["python", "/app/entrypoint.py"]
