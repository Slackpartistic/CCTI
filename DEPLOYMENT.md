# CCTI Server Deployment: Step by Step

This project should run as two separate jobs:

1. `pipeline` fetches and processes CTI from MISP.
2. `api` serves the dashboard/API from the generated data.

## Step 1: Prepare Secrets

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and set:

```bash
MISP_BASE_URL=https://your-misp-server
MISP_API_KEY=your-real-api-key
MISP_EVENT_LIMIT=200
```

Do not commit `.env`.

## Step 2: Deploy

```bash
./deploy.sh
```

The deployment script performs the standard server deployment:

- Pulls the latest code with `git pull --ff-only`.
- Builds the Docker image.
- Runs the CTI pipeline job.
- Starts or restarts the API service.
- Verifies `/api/v1/health`.

Useful deployment options:

```bash
SKIP_PULL=1 ./deploy.sh
SKIP_BUILD=1 ./deploy.sh
SKIP_PIPELINE=1 ./deploy.sh
BRANCH=main ./deploy.sh
```

The pipeline generates or updates:

```text
data/cleaned/
ner/
cti_microservice_v1/curated_threats_stix3.json
data/recommendations/
cti_microservice_v1/vector_store/
```

## Step 3: Start The API Manually

Dashboard-only mode starts fastest and is the default. Use this command when running the API without the deployment script:

```bash
docker compose up -d api
```

Open:

```text
http://localhost:8000
```

Health check:

```bash
curl http://localhost:8000/api/v1/health
```

## Step 4: Enable Full RAG Mode

In `.env`, change:

```bash
APP_MODULE=cti_microservice_v1.api:app
```

Then restart:

```bash
docker compose up -d api
```

Full RAG mode loads ChromaDB and transformer/LLM dependencies, so startup is slower and needs more memory.

## Step 5: Deploy On DigitalOcean

On a Droplet:

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-plugin git
sudo systemctl enable --now docker
git clone <your-repository-url> CCTI
cd CCTI
cp .env.example .env
```

Edit `.env`, then deploy:

```bash
./deploy.sh
```

## Step 6: Schedule Pipeline Updates

Run every 6 hours with cron:

```bash
crontab -e
```

Add:

```cron
0 */6 * * * cd /opt/CCTI && SKIP_PULL=1 SKIP_BUILD=1 ./deploy.sh >> /var/log/ccti-deploy.log 2>&1
```

Adjust `/opt/CCTI` to the actual repo path on your server.

## Step 7: Check Logs

```bash
docker compose logs -f api
docker compose --profile jobs run --rm pipeline
tail -f /var/log/ccti-deploy.log
```
