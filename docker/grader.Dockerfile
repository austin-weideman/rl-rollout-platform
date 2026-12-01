FROM python:3.13-slim
ARG PACKAGE
RUN useradd --uid 10002 --create-home grader
COPY src/${PACKAGE} /app/${PACKAGE}
WORKDIR /app
USER grader
