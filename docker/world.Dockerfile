FROM python:3.13-slim
RUN useradd --uid 10001 --create-home agent && mkdir /data && chown agent:agent /data
COPY src/helpdesk_world /app/helpdesk_world
WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
