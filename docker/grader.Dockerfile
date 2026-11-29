FROM python:3.13-slim
RUN useradd --uid 10002 --create-home grader
COPY src/helpdesk_grader /app/helpdesk_grader
WORKDIR /app
USER grader
