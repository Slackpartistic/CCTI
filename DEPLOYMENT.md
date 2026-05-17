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

## Step 2: Build The Container

```bash
docker compose build
```

The image installs the Python dependencies and the spaCy English model used by the NER step.

## Step 3: Run The Pipeline

```bash
docker compose --profile jobs run --rm pipeline
```

This generates or updates:

```text
data/cleaned/
ner/
cti_microservice_v1/curated_threats_stix3.json
data/recommendations/
cti_microservice_v1/vector_store/
```

## Step 4: Start The API

Dashboard-only mode starts fastest and is the default:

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

## Step 5: Enable Full RAG Mode

In `.env`, change:

```bash
APP_MODULE=cti_microservice_v1.api:app
```

Then restart:

```bash
docker compose up -d api
```

Full RAG mode loads ChromaDB and transformer/LLM dependencies, so startup is slower and needs more memory.

## Step 6: Deploy On DigitalOcean

On a Droplet:

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-plugin git
sudo systemctl enable --now docker
git clone <your-repository-url> CCTI
cd CCTI
cp .env.example .env
```

Edit `.env`, then:

```bash
docker compose build
docker compose --profile jobs run --rm pipeline
docker compose up -d api
```

## Step 7: Schedule Pipeline Updates

Run every 6 hours with cron:

```bash
crontab -e
```

Add:

```cron
0 */6 * * * cd /opt/CCTI && docker compose --profile jobs run --rm pipeline >> /var/log/ccti-pipeline.log 2>&1
```

Adjust `/opt/CCTI` to the actual repo path on your server.

## Step 8: Check Logs

```bash
docker compose logs -f api
docker compose --profile jobs run --rm pipeline
```

## Step 9: Recommended Repo Cleanup Later

After Docker is working, reorganise the code gradually:

```text
app/                 FastAPI service
pipeline/            MISP fetch, filtering, NER, STIX, recommendations
data/                local/generated CTI data
profiles/            organisation profile JSON
docs/                project documents
tests/               shared tests
```

Avoid doing this restructure before deployment works, because path changes may break the current pipeline.
