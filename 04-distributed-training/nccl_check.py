"""
nccl_check.py - 학습 전에 멀티노드 GPU 통신(NCCL)을 점검하는 간단한 벤치마크

확인하는 것
  1) 모든 rank 가 rendezvous 에 성공하는지 (노드 간 TCP 연결, MASTER_ADDR 해석)
  2) 각 rank 가 올바른 GPU 를 보고 있는지 (hostname / LOCAL_RANK / GPU 이름)
  3) all_reduce 결과가 정확한지 (값 검증)
  4) 메시지 크기별 all_reduce 대역폭 (algbw / busbw)

busbw (bus bandwidth) = algbw * 2 * (n-1) / n
  ring all-reduce 에서 각 GPU 가 실제로 주고받는 데이터량 기준 대역폭으로,
  하드웨어 링크 속도와 직접 비교할 수 있는 값입니다 (nccl-tests 와 같은 정의).
  g6e.12xlarge (100 Gbps = 12.5 GB/s, EFA 미사용 TCP) 에서는 노드 간 busbw 가 수 GB/s ~ 10 GB/s 수준이 정상.
"""

import os
import socket
import time

import torch
import torch.distributed as dist


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()

    # 1) 각 rank 정보 모아서 rank0 이 출력
    info = f"rank={rank:2d} local_rank={local_rank} host={socket.gethostname()} gpu={torch.cuda.get_device_name()}"
    gathered = [None] * world
    dist.all_gather_object(gathered, info)
    if rank == 0:
        print("\n".join(gathered), flush=True)

    # 2) 정확성 검증: 각 rank 가 (rank+1) 을 더하면 합은 world*(world+1)/2
    t = torch.full((1024,), float(rank + 1), device=device)
    dist.all_reduce(t)
    expected = world * (world + 1) / 2
    ok = torch.allclose(t, torch.full_like(t, expected))
    if rank == 0:
        print(f"\n[correctness] all_reduce sum = {t[0].item():.0f} (expected {expected:.0f}) -> {'OK' if ok else 'FAIL'}")

    # 3) 대역폭 측정 (bf16 텐서, 크기별)
    if rank == 0:
        print(f"\n{'size':>10} {'time(ms)':>10} {'algbw(GB/s)':>12} {'busbw(GB/s)':>12}")
    for size_mb in [1, 8, 64, 256, 1024]:
        n = size_mb * 2**20 // 2  # bf16 = 2 bytes
        x = torch.randn(n, device=device, dtype=torch.bfloat16)
        for _ in range(3):  # warmup (NCCL 통신 채널 생성 등)
            dist.all_reduce(x)
        torch.cuda.synchronize()
        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        algbw = (n * 2) / dt / 1e9
        busbw = algbw * 2 * (world - 1) / world
        if rank == 0:
            print(f"{size_mb:>8}MB {dt * 1000:>10.2f} {algbw:>12.2f} {busbw:>12.2f}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
