# Pinned environment for the notebook and its Python script export, plus the test
# suites that guard them. The dashboard is out of scope here and gets its own image.
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /work
COPY requirements-ci.txt requirements-typing.in requirements-typing.lock /work/

# Torch comes from the official CPU wheel index; installing it first stops the
# default index from resolving the multi-gigabyte CUDA distribution. The tool lock
# carries nbconvert, nbclient and pydantic, which the notebook recovery path needs.
RUN grep -E '^torch==' requirements-ci.txt > /tmp/requirements-torch.txt \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/requirements-torch.txt \
    && python -m pip install -r requirements-ci.txt \
    && python -m pip install --constraint requirements-ci.txt -r requirements-typing.lock \
    && python -m pip check \
    && useradd --create-home --uid 10001 abacus

# The shared package resolves from the mounted checkout rather than from a copy
# baked into the image. A path file rather than PYTHONPATH, so that isolated
# subprocesses (python -I, which ignores the environment) still resolve it.
RUN echo /work/src > "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/abacus-work-src.pth"

USER 10001:10001

EXPOSE 8888

CMD ["python", "-m", "jupyterlab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/work"]
