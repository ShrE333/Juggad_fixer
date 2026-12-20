#!/bin/bash
# LocalStack init hook (runs when LocalStack is ready). Idempotent.
REGION="${AWS_DEFAULT_REGION:-ap-southeast-2}"
export AWS_DEFAULT_REGION="$REGION"

awslocal dynamodb create-table \
  --table-name jugaad_fixer \
  --attribute-definitions AttributeName=pk,AttributeType=S \
  --key-schema AttributeName=pk,KeyType=HASH \
  --billing-mode PAY_PER_REQUEST >/dev/null 2>&1 || echo "dynamodb table already exists"

awslocal dynamodb update-time-to-live \
  --table-name jugaad_fixer \
  --time-to-live-specification "Enabled=true,AttributeName=ttl" >/dev/null 2>&1 || echo "ttl already set"

awslocal s3api create-bucket \
  --bucket jugaad-fixer \
  --create-bucket-configuration "LocationConstraint=$REGION" >/dev/null 2>&1 || echo "bucket already exists"

awslocal sqs create-queue --queue-name jugaad-followups >/dev/null 2>&1 || echo "queue already exists"

echo "jugaad-fixer localstack ready: table jugaad_fixer, bucket jugaad-fixer, queue jugaad-followups"
