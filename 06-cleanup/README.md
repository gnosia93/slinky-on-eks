# 6. 리소스 정리

> ⚠️ 기본 구성(g6.12xlarge × 2)은 GPU 노드만 시간당 약 $9.2, 시스템 노드와 EKS까지 합치면 약 $10이 과금됩니다. 실습이 끝나면 바로 정리하세요.

```bash
source env.sh
./06-cleanup/cleanup.sh               # 클러스터, EFS, 보안그룹 삭제 (확인 프롬프트 있음)
DELETE_ECR=1 ./06-cleanup/cleanup.sh  # ECR 이미지까지 삭제
```

삭제 순서:
1. Helm 릴리스(slurm, slurm-operator, CRD, cert-manager, device plugin)와 PVC/PV
2. EFS mount target과 파일시스템 (**/shared 데이터 영구 삭제**)
3. EFS 보안 그룹
4. `eksctl delete cluster` (노드그룹, VPC, NAT Gateway, IAM 역할)
5. (선택) ECR 리포지토리

CodeBuild로 이미지를 빌드했다면 아래 리소스도 남아 있습니다(과금은 거의 없음).

```bash
aws codebuild delete-project --name ${CLUSTER_NAME}-image-build --region $AWS_REGION
aws iam delete-role-policy --role-name ${CLUSTER_NAME}-codebuild-role --policy-name build
aws iam delete-role --role-name ${CLUSTER_NAME}-codebuild-role
aws s3 rb s3://${CLUSTER_NAME}-build-${AWS_ACCOUNT_ID}-${AWS_REGION} --force
aws logs delete-log-group --log-group-name /aws/codebuild/${CLUSTER_NAME}-image-build --region $AWS_REGION   # 빌드 로그
```

잠시 쉬는 동안 GPU 과금만 멈추고 싶다면:

```bash
eksctl scale nodegroup --cluster $CLUSTER_NAME --region $AWS_REGION --name gpu --nodes 0
# 다시 시작할 때
eksctl scale nodegroup --cluster $CLUSTER_NAME --region $AWS_REGION --name gpu --nodes 4
```
