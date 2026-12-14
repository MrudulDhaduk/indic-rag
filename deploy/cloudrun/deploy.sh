#!/usr/bin/env bash
# Deploy indic-rag to Google Cloud Run. Run it in Google Cloud Shell (gcloud is ready there):
#   deploy/cloudrun/deploy.sh <project-id> [region]
# Re-running rebuilds the image and updates the service; the API key is asked for only once.
set -euo pipefail
PROJECT="${1:?usage: $0 <project-id> [region]}"
REGION="${2:-us-central1}"
SERVICE=indic-rag
REPO=indic-rag
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPO/app:latest"
cd "$(dirname "$0")/../.."

echo "== project $PROJECT, region $REGION"
gcloud config set project "$PROJECT" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com

NUMBER=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
SA="$NUMBER-compute@developer.gserviceaccount.com"   # used by Cloud Build and Cloud Run here
echo "== permissions for $SA"
for role in roles/artifactregistry.writer roles/logging.logWriter roles/storage.objectViewer; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" \
    --role="$role" --condition=None >/dev/null
done

echo "== image repository"
gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 \
  || gcloud artifacts repositories create "$REPO" --repository-format=docker --location "$REGION"

echo "== Gemini key (stored in Secret Manager, never in the image)"
if ! gcloud secrets describe llm-api-key >/dev/null 2>&1; then
  read -r -s -p "Paste your Gemini API key and press Enter (input is hidden): " KEY; echo
  [ -n "$KEY" ] || { echo "no key given"; exit 1; }
  printf '%s' "$KEY" | gcloud secrets create llm-api-key --data-file=- --replication-policy=automatic
  unset KEY
fi
gcloud secrets add-iam-policy-binding llm-api-key --member="serviceAccount:$SA" \
  --role=roles/secretmanager.secretAccessor >/dev/null

echo "== building the image in Cloud Build (~10-15 min; it bakes the model and verifies it)"
gcloud builds submit --tag "$IMAGE" --timeout=45m .

echo "== deploying the service"
sed "s#IMAGE_PLACEHOLDER#$IMAGE#" deploy/cloudrun/service.yaml > "${TMPDIR:-/tmp}/indic-rag-service.yaml"
gcloud run services replace "${TMPDIR:-/tmp}/indic-rag-service.yaml" --region "$REGION"
gcloud run services add-iam-policy-binding "$SERVICE" --region "$REGION" \
  --member=allUsers --role=roles/run.invoker >/dev/null

URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')
echo
echo "deployed: $URL"
echo "check it:  scripts/smoke_test.sh $URL"
