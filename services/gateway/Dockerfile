FROM nginxinc/nginx-unprivileged:1.27-alpine
COPY services/gateway/nginx.conf /etc/nginx/nginx.conf
# rendered by the image's entrypoint (envsubst) into NGINX_ENVSUBST_OUTPUT_DIR=/tmp at start
COPY services/gateway/qsp-env.conf.template /etc/nginx/templates/qsp-env.conf.template
EXPOSE 8080
