# 1. Aşama: Maven ile Spring Boot + Frontend derlemesi
FROM maven:3.9-eclipse-temurin-17 AS builder
WORKDIR /workspace

COPY backend/pom.xml ./backend/pom.xml
RUN mvn -f backend/pom.xml dependency:go-offline -B

COPY backend/src ./backend/src
COPY frontend ./frontend
RUN mvn -f backend/pom.xml clean package -DskipTests -B

# 2. Aşama: Hafif çalışma imajı (Render 512MB ücretsiz plan uyumlu)
FROM eclipse-temurin:17-jre-alpine
WORKDIR /app

COPY --from=builder /workspace/backend/target/face-skin-analysis-backend-*.jar /app/app.jar

ENV PORT=8080
EXPOSE 8080

ENTRYPOINT ["sh", "-c", "java -Xmx384m -Dserver.port=${PORT:-8080} -jar /app/app.jar"]
