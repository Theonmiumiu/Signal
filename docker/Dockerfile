FROM python:3.13-slim

# Keep numerical libraries within the two CPUs assigned to the experiment.
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

RUN python -m pip install --no-cache-dir \
    numpy==2.3.5 scipy==1.16.3 pandas==2.3.3 scikit-learn==1.7.2 \
    statsmodels==0.14.6 matplotlib==3.10.7 cloudpickle==3.1.2 jieba==0.42.1

RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        procps psmisc lsof time \
        ripgrep fd-find tree jq file less patch \
        zip unzip bzip2 xz-utils zstd \
    && ln -s /usr/bin/fdfind /usr/local/bin/fd \
    && rm -rf /var/lib/apt/lists/*

# Match ROLE_UIDS in agents/sandbox.py so ps and lsof can resolve both users.
RUN useradd --uid 10001 --user-group --no-create-home --home-dir /workspace/a --shell /usr/sbin/nologin agent_a \
    && useradd --uid 10002 --user-group --no-create-home --home-dir /workspace/b --shell /usr/sbin/nologin agent_b
