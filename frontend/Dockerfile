# Build stage
FROM node:18-alpine AS build

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

# Production stage
FROM nginx:alpine

COPY --from=build /app/dist /usr/share/nginx/html
# Note: In a real setup, we would copy a custom nginx.conf to handle routing
# For MVP, default is fine if no complex routing is needed
EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
