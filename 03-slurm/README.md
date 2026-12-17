# 3. Slinky로 Slurm 클러스터 설치

## Slinky란?

[Slinky](https://github.com/SlinkyProject/slurm-operator)는 SchedMD(Slurm 개발사)가 만든 **Kubernetes용 Slurm Operator**입니다.
Slurm의 각 구성 요소를 CRD(Custom Resource)로 정의하고, 오퍼레이터가 이를 Pod로 실행하고 관리합니다.

| CRD | Slurm 구성 요소 | 이 워크샵의 Pod |
|---|---|---|
| `Controller` | slurmctld (스케줄러, 상태 관리) | `slurm-controller-0` |
| `RestApi` | slurmrestd (REST API) | `slurm-restapi-*` |
| `LoginSet` | 로그인 노드 (sackd + sshd) | `slurm-login-slinky-*` |
| `NodeSet` | slurmd (컴퓨트 노드) | `slurm-worker-gpu-0`, `-1` |
| `Accounting` | slurmdbd (선택, 이 워크샵에서는 미사용) | - |

```
     helm install slurm  ──▶  Controller / RestApi / LoginSet / NodeSet CR 생성
                                             │
                       slurm-operator(감시) ──┘──▶ StatefulSet/Pod 생성, slurm.conf 렌더링,
                                                   노드 등록/해제, 스케일링 처리
```

**NodeSet Pod 하나 = Slurm 노드 하나**입니다. 이 워크샵은 GPU 노드 1대에 slurmd Pod 1개를 두고, 그 Pod에 GPU 4장, CPU 44개, 메모리 160GiB를 할당합니다.
Slurm 입장에서는 `gpu-0`, `gpu-1`이라는 GPU 4장짜리 노드 2대로 보입니다. NodeSet 이름 `gpu`가 노드 이름 접두어이자 파티션 이름이 됩니다.

## 3.1 설치

```bash
source env.sh
./03-slurm/install.sh
```

설치 순서:
1. **cert-manager**: slurm-operator admission webhook의 TLS 인증서를 발급합니다.
2. **slurm-operator-crds**: CRD를 설치합니다.
3. **slurm-operator**: `slinky` 네임스페이스에 설치합니다.
4. **slurm**: `slurm` 네임스페이스에 [`slurm-values.yaml`](slurm-values.yaml)로 설치하고, 이미지 주소는 `--set`으로 주입합니다.

```bash
kubectl -n slurm get pods -o wide
# NAME                                  READY   STATUS    NODE
# slurm-controller-0                    3/3     Running   (system)
# slurm-login-slinky-xxxxx              1/1     Running   (system)
# slurm-restapi-xxxxx                   1/1     Running   (system)
# slurm-worker-gpu-0                    2/2     Running   (gpu)    ← 첫 이미지 pull 에 3~5분
# slurm-worker-gpu-1                    2/2     Running   (gpu)
```

## 3.2 `slurm-values.yaml` 핵심 설정

```yaml
configFiles:
  gres.conf: |
    AutoDetect=nvidia          # slurmd 가 NVML 로 컨테이너에 보이는 GPU 를 자동 탐지

controller:
  extraConfMap:
    GresTypes: "gpu"           # GPU 를 GRES 로 사용

nodesets:
  gpu:
    replicas: 2
    slurmd:
      resources:
        limits:
          nvidia.com/gpu: 4    # device plugin 이 GPU 4장을 Pod 에 할당
      volumeMounts:
        - { name: shared, mountPath: /shared }    # EFS
        - { name: dshm,   mountPath: /dev/shm }   # NCCL 공유 메모리 (기본 64MB 로는 부족)
    extraConfMap:
      Gres: ["gpu:4"]          # slurmd --conf "Gres=gpu:4"
    partition:
      enabled: true            # 'gpu' 파티션 자동 생성
```

> **`/dev/shm`을 꼭 늘려야 하는 이유**: 컨테이너의 기본 `/dev/shm`은 64MB입니다. NCCL은 같은 노드 안의 GPU 간 통신(SHM transport)에 공유 메모리를 쓰고, PyTorch DataLoader worker도 공유 메모리로 텐서를 넘깁니다. 크기가 부족하면 `NCCL error: unhandled system error`나 `Bus error`가 납니다.

## 3.3 로그인 노드 접속과 확인

```bash
./03-slurm/sync-code.sh     # 04, 05 실습 코드를 /shared/workshop 으로 복사
./03-slurm/login.sh         # 로그인 Pod 셸 접속 (kubectl exec)
```

로그인 노드에서 실행합니다.

```bash
sinfo -o "%P %D %t %c %m %G"
# PARTITION NODES STATE CPUS MEMORY GRES
# gpu*      2     idle  48   186130 gpu:4(S:0)

scontrol show node gpu-0 | grep -E "Gres|RealMemory"

# 노드 2대에서 GPU 확인
srun -p gpu -N2 --ntasks-per-node=1 --gpus-per-node=4 bash -c 'echo "$(hostname): $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c)"'
# gpu-0: 4 NVIDIA L4, 23034 MiB, 580.196.11
# gpu-1: 4 NVIDIA L4, 23034 MiB, 580.196.11

# PyTorch 에서 GPU 확인
srun -p gpu -N1 --gpus-per-node=4 python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.get_device_name())"
# 2.15.0+cu132 13.2 4 NVIDIA L4
```

> 로그인 Service는 `ClusterIP`라서 인터넷에 SSH 포트를 노출하지 않습니다. SSH가 필요하면 `loginsets.slinky.rootSshAuthorizedKeys`에 공개키를 넣고 Service 타입을 `LoadBalancer`로 바꾸세요. 이때 보안 그룹에서 접근 IP를 반드시 제한해야 합니다.

## 자주 쓰는 Slurm 명령

| 명령 | 설명 |
|---|---|
| `sinfo` | 파티션과 노드 상태 |
| `squeue` | 대기 및 실행 중인 job |
| `sbatch job.sbatch [args]` | 배치 job 제출 |
| `srun ...` | 대화형/즉시 실행 |
| `scancel <jobid>` | job 취소 |
| `scontrol show job <jobid>` | job 상세 (할당 노드, 종료 코드) |
| `tail -f <name>-<jobid>.out` | job 로그 실시간 확인 |

## 트러블슈팅

| 증상 | 원인 / 조치 |
|---|---|
| slurmd Pod `Pending` | `kubectl describe pod` → GPU/CPU/메모리 요청이 노드 allocatable보다 크지 않은지, device plugin이 동작하는지 확인 |
| `sinfo`에서 노드가 `down`/`drain` | `scontrol show node gpu-0`의 Reason 확인. Kubernetes 노드를 cordon/drain하면 operator가 Slurm 노드도 DRAIN으로 바꿉니다. GRES 개수 불일치(`gres/gpu count reported lower`)라면 Pod의 GPU limit과 `Gres=gpu:N`을 맞추세요. |
| `srun: error: Unable to allocate resources: Requested node configuration is not available` | `--cpus-per-task`나 `--mem`이 노드가 등록한 값보다 큽니다. `sinfo -o "%c %m"`로 확인하세요. |
| `helm upgrade` 시 `cannot change ClusterName after deployment` | `clusterName`은 배포 후 바꿀 수 없습니다. 바꾸려면 `helm uninstall slurm`, controller PVC 삭제 후 재설치하세요. |
| `ImagePullBackOff` | ECR 주소와 태그(`env.sh`의 `IMAGE_TAG`), 노드 IAM 역할의 ECR 읽기 권한 확인 |
