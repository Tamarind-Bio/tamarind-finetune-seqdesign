# SeqDesign family-model training. Public base image only. There was no image recipe for the built-in tool (the ECR repo
# `seqdesign` has no Dockerfile in any repo we could read), so this is built from upstream at a pinned commit; the torch
# and library versions are chosen here (upstream requires only torch>=1.2 and unpinned libraries).
FROM pytorch/pytorch:2.2.2-cuda11.8-cudnn8-runtime

# The SDK from a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
# tensorboard is imported by upstream's model_logging (it is not in upstream's requirements.txt); gitpython by its utils.
RUN pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
    numpy==1.26.4 \
    scipy==1.13.1 \
    scikit-learn==1.5.2 \
    pandas==2.2.3 \
    biopython==1.84 \
    pillow==10.4.0 \
    gitpython==3.1.43 \
    tensorboard==2.17.1

# Upstream's seqdesign_pt/utils.py imports gitpython at import time and reads the git hash for a log line; this image has no
# git binary, so tell gitpython to import quietly (the hash then prints as None).
ENV GIT_PYTHON_REFRESH=quiet \
    PYTHONUNBUFFERED=1

# Nothing to bake: the model trains from scratch, there are no pretrained weights.
WORKDIR /app
COPY . /app
