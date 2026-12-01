FROM python:3.13-slim
ARG PACKAGE
RUN useradd --uid 10001 --create-home agent && mkdir /data && chown agent:agent /data
COPY src/${PACKAGE} /app/${PACKAGE}
WORKDIR /app
USER agent
CMD ["sleep", "infinity"]
