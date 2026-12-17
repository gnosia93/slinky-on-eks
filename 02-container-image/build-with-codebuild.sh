#!/usr/bin/env bash
# =============================================================================
# 02-container-image/build-with-codebuild.sh
#   로컬 Docker 없이 AWS CodeBuild(x86_64)에서 이미지를 빌드해 ECR 로 push 합니다.
#   - Apple Silicon Mac 에서 amd64 에뮬레이션 빌드(매우 느림)를 피할 수 있고
#   - 리전 내부에서 ECR 로 push 하므로 10GB 이미지 업로드가 빠릅니다.
#
#   생성 리소스: S3 버킷(소스 zip), IAM 역할(CodeBuild 용), CodeBuild 프로젝트, ECR 리포지토리 2개
#   소요 시간: 약 15~25분
# =============================================================================
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$(dirname "$0")"

PROJECT="${CLUSTER_NAME}-image-build"
ROLE_NAME="${CLUSTER_NAME}-codebuild-role"
BUCKET="${CLUSTER_NAME}-build-${AWS_ACCOUNT_ID}-${AWS_REGION}"

# ---------------------------------------------------------------------------
# 1) ECR 리포지토리
# ---------------------------------------------------------------------------
for repo in "${CLUSTER_NAME}/slurmd-pytorch" "${CLUSTER_NAME}/login-pytorch"; do
  aws ecr describe-repositories --region "$AWS_REGION" --repository-names "$repo" >/dev/null 2>&1 \
    || aws ecr create-repository --region "$AWS_REGION" --repository-name "$repo" >/dev/null
done

# ---------------------------------------------------------------------------
# 2) S3 버킷 + 소스 업로드 (Dockerfile, requirements.txt, buildspec.yml)
# ---------------------------------------------------------------------------
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  aws s3api create-bucket --bucket "$BUCKET" --region "$AWS_REGION" \
    --create-bucket-configuration "LocationConstraint=${AWS_REGION}" >/dev/null
  aws s3api put-public-access-block --bucket "$BUCKET" \
    --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
fi
TMPZIP="$(mktemp -d)/source.zip"
zip -q -j "$TMPZIP" Dockerfile requirements.txt buildspec.yml
aws s3 cp "$TMPZIP" "s3://${BUCKET}/source.zip" --quiet

# ---------------------------------------------------------------------------
# 3) CodeBuild IAM 역할 (ECR push, S3 read, CloudWatch Logs)
# ---------------------------------------------------------------------------
if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "codebuild.amazonaws.com"}, "Action": "sts:AssumeRole"}]
  }' >/dev/null
  echo "    IAM 역할 생성 - 전파 대기 (15s)"; sleep 15
fi
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name build --policy-document "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [
    {\"Effect\": \"Allow\", \"Action\": [\"logs:CreateLogGroup\", \"logs:CreateLogStream\", \"logs:PutLogEvents\"], \"Resource\": \"*\"},
    {\"Effect\": \"Allow\", \"Action\": [\"ecr:GetAuthorizationToken\"], \"Resource\": \"*\"},
    {\"Effect\": \"Allow\", \"Action\": [\"ecr:BatchCheckLayerAvailability\", \"ecr:InitiateLayerUpload\", \"ecr:UploadLayerPart\",
       \"ecr:CompleteLayerUpload\", \"ecr:PutImage\", \"ecr:BatchGetImage\", \"ecr:GetDownloadUrlForLayer\"],
     \"Resource\": \"arn:aws:ecr:${AWS_REGION}:${AWS_ACCOUNT_ID}:repository/${CLUSTER_NAME}/*\"},
    {\"Effect\": \"Allow\", \"Action\": [\"s3:GetObject\", \"s3:GetObjectVersion\"], \"Resource\": \"arn:aws:s3:::${BUCKET}/*\"},
    {\"Effect\": \"Allow\", \"Action\": [\"s3:GetBucketLocation\", \"s3:ListBucket\"], \"Resource\": \"arn:aws:s3:::${BUCKET}\"}
  ]}"
ROLE_ARN=$(aws iam get-role --role-name "$ROLE_NAME" --query 'Role.Arn' --output text)
# IAM 정책은 전파에 수 초~수십 초가 걸림. 바로 빌드하면 Logs 권한 오류(CLIENT_ERROR)가 날 수 있음
echo "    IAM 정책 전파 대기 (20s)"; sleep 20

# ---------------------------------------------------------------------------
# 4) CodeBuild 프로젝트 (privilegedMode=true -> docker build 가능)
#    BUILD_GENERAL1_LARGE: 8 vCPU / 15GB RAM / 128GB 디스크
# ---------------------------------------------------------------------------
ENV_JSON="{\"type\":\"LINUX_CONTAINER\",\"image\":\"aws/codebuild/amazonlinux-x86_64-standard:5.0\",\"computeType\":\"BUILD_GENERAL1_LARGE\",\"privilegedMode\":true}"
if aws codebuild batch-get-projects --region "$AWS_REGION" --names "$PROJECT" \
     --query 'projects[0].name' --output text 2>/dev/null | grep -q "$PROJECT"; then
  aws codebuild update-project --region "$AWS_REGION" --name "$PROJECT" \
    --source "type=S3,location=${BUCKET}/source.zip" --environment "$ENV_JSON" \
    --service-role "$ROLE_ARN" >/dev/null
else
  # 역할 전파 지연으로 실패할 수 있어 재시도
  for i in 1 2 3 4 5; do
    aws codebuild create-project --region "$AWS_REGION" --name "$PROJECT" \
      --source "type=S3,location=${BUCKET}/source.zip" \
      --artifacts type=NO_ARTIFACTS --environment "$ENV_JSON" \
      --service-role "$ROLE_ARN" --timeout-in-minutes 90 >/dev/null && break
    echo "    create-project 재시도 ($i)"; sleep 10
  done
fi

# ---------------------------------------------------------------------------
# 5) 빌드 시작 + 완료 대기
# ---------------------------------------------------------------------------
BUILD_ID=$(aws codebuild start-build --region "$AWS_REGION" --project-name "$PROJECT" \
  --environment-variables-override \
    "name=ECR_REGISTRY,value=${ECR_REGISTRY}" \
    "name=SLURMD_IMAGE_REPO,value=${SLURMD_IMAGE_REPO}" \
    "name=LOGIN_IMAGE_REPO,value=${LOGIN_IMAGE_REPO}" \
    "name=IMAGE_TAG,value=${IMAGE_TAG}" \
    "name=SLURM_IMAGE_TAG,value=${SLURM_IMAGE_TAG}" \
  --query 'build.id' --output text)
echo ">>> CodeBuild 시작: $BUILD_ID"
echo "    콘솔: https://${AWS_REGION}.console.aws.amazon.com/codesuite/codebuild/projects/${PROJECT}/history"

while true; do
  read -r STATUS PHASE < <(aws codebuild batch-get-builds --region "$AWS_REGION" --ids "$BUILD_ID" \
    --query 'builds[0].[buildStatus,currentPhase]' --output text)
  echo "    $(date +%H:%M:%S) status=$STATUS phase=$PHASE"
  [[ "$STATUS" != "IN_PROGRESS" ]] && break
  sleep 30
done

if [[ "$STATUS" != "SUCCEEDED" ]]; then
  echo "빌드 실패. 로그:"
  LOG_GROUP=$(aws codebuild batch-get-builds --region "$AWS_REGION" --ids "$BUILD_ID" --query 'builds[0].logs.groupName' --output text)
  LOG_STREAM=$(aws codebuild batch-get-builds --region "$AWS_REGION" --ids "$BUILD_ID" --query 'builds[0].logs.streamName' --output text)
  aws logs get-log-events --region "$AWS_REGION" --log-group-name "$LOG_GROUP" --log-stream-name "$LOG_STREAM" \
    --limit 60 --query 'events[].message' --output text
  exit 1
fi
echo "완료:"
echo "  ${SLURMD_IMAGE_REPO}:${IMAGE_TAG}"
echo "  ${LOGIN_IMAGE_REPO}:${IMAGE_TAG}"
