FROM node:22-alpine AS build
WORKDIR /src
COPY services/ui-workbench/package.json services/ui-workbench/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY services/ui-workbench/ ./
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.27-alpine
COPY services/ui-workbench/nginx.conf /etc/nginx/nginx.conf
COPY --from=build /src/dist /usr/share/nginx/html
EXPOSE 8080
